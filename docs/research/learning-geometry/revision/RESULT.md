# Learning from variable histories widened the direct reader’s lead

The ordinary advantage depended on training the GRU with different forecaster histories. Giving the heads the same histories through a fixed random GRU left almost no observed gap. Training the GRU on identical sequences also left little gap. This narrows the explanation to how the encoder and readouts train together on this panel. Whether recent source reliability was useful remains unresolved.

![Effect of training on the direct advantage](encoder.svg)

## Paired test

The advantage G is gate minus direct log loss in nats per pair. Each row compares training the GRU against freezing it at the original random initialization. The bottom row subtracts the constant-input effect from the factual effect.

| Change in G | Ordinary | Shock | All |
|---|---:|---:|---:|
| Factual histories | .04068 [.01392, .07586] | .02448 [.00650, .04369] | .03984 [.01687, .07163] |
| Constant histories | .00161 [−.00153, .00491] | .00160 [−.00211, .00555] | .00141 [−.00128, .00423] |
| Difference | **.03907 [.01373, .07345]** | .02288 [.00613, .04157] | .03843 [.01646, .06952] |

The primary ordinary contrast cleared the prespecified positive lower bound. All five seed estimates were positive (.01746 to .08189). Deleting one respondent and every pair containing that ID gave .03625 to .04164. This range measures sensitivity, not independent source replication.

On ordinary pairs, training with factual histories reduced direct loss by .00567 [−.00958, .01877] and increased gate loss by .03501 [−.00196, .08267]. Most of the point difference came from the gate. Neither individual ordinary effect excludes zero. The paired contrast can be clearer because both models encounter the same difficult quarters.

On shocks, training the factual direct encoder saved .01685 [.00681, .02691] over freezing it. Both controls still encode the same available records. This secondary result is compatible with the earlier finding that shifting histories back a year had little clear effect. Learning may use persistent features or missingness. The experiment cannot distinguish them from recent reliability.

## Loss and calibration

Cells give loss and confidence minus accuracy in percentage points. Ordinary estimates all exceed the .69315 equal-probability loss. Smaller relative loss alone does not establish an operational improvement.

| Input and GRU | Ordinary direct | Ordinary gate | Shock direct | Shock gate |
|---|---:|---:|---:|---:|
| Factual, trained | .74207 / +11.12 | .78017 / +16.23 | .50294 / +0.43 | .55621 / +0.36 |
| Factual, frozen | .74774 / +12.49 | .74516 / +14.75 | .51978 / +2.27 | .54858 / −1.52 |
| Constant, trained | .73856 / +11.68 | .74118 / +15.22 | .52222 / +1.94 | .55116 / −1.89 |
| Constant, frozen | .73815 / +11.51 | .73915 / +14.99 | .51881 / +1.66 | .54614 / −1.96 |

## What the experiment identifies

Each constant sequence has twelve all-zero input slots throughout training and evaluation. A biased GRU can still produce a nonzero vector c shared by every source. At fixed weights its contribution to the first affine layer is exactly absorbed by replacing b with b + Wc. Training that vector can change optimization even though it adds no source-specific information. The paired subtraction measures the extra shift when source histories vary. It cannot isolate a particular GRU coordinate or distinguish optimization from added capacity. Freezing also removes encoder gradients from global clipping. Readout packages retain their original temperature and support differences.

This is a frozen diagnostic on an opened retrospective panel of state and local government spending revisions. Four respondent folds, five seeds, 256 AdamW steps, 24,576 identical sampled targets within each matched comparison. Third estimates through q−3 enter the original history. Individual response timestamps remain unverified. There are 1,810 ordinary pairs across 28 observed quarters and 716 shock pairs across 24. We average seeds and pairs within date, then weight dates equally. Intervals use 20,000 paired circular four-observed-quarter block draws conditional on the five seeds. Shock and overall analyses are descriptive. No independent confirmation or equivalence claim.

Checkpoint replay matched all 40 original predictions across fold, seed and arm. Eight retrained originals matched within tolerance. All 120 new fits passed encoder-change and reversal checks. An independent calculation reproduced the interaction for every date. The registered comparison is complete.
