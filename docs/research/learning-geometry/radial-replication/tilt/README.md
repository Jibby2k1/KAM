# Calibration transfers, but a frequency table still wins

[What happens when the model starts with the same frequency table?](../context-prior/README.md)

A correction learned from Python standard-library openings lowered next-token loss on new SciPy and SymPy modules and pandas docstrings. **A table of token frequencies from those same development openings scored better than either corrected neural network on every panel.** Both models benefited. These results concern a shift from news and biomedical pretraining to scientific Python.

![Fixed and learned corrections and their KL costs](calibration.png)

## What the models predicted

All numbers below are perplexities. Lower is better. Every network was evaluated on identical text before and after correction. The table uses no preceding tokens. It counts all 2,046 vocabulary entries and adds half a count to each.

| Collection | Model | Raw | Fixed | Fitted | Prefix mixture | Development table |
|---|---|---:|---:|---:|---:|---:|
| SciPy | Dot | 1327.92 | 582.33 | 572.27 | 572.71 | 284.88 |
| SciPy | Radial | 1286.28 | 571.17 | 562.96 | 563.44 | 284.88 |
| SymPy | Dot | 1190.71 | 654.13 | 656.76 | 652.40 | 369.77 |
| SymPy | Radial | 1153.15 | 641.43 | 644.53 | 640.57 | 369.77 |
| pandas docstrings | Dot | 367.20 | 268.51 | 280.94 | 275.43 | 267.12 |
| pandas docstrings | Radial | 374.95 | 264.14 | 274.64 | 271.94 | 267.12 |

The table beats the **fitted** networks. The fixed radial correction narrowly beat the table on pandas. The comparison also changes the number of token scores adjusted, so the result alone cannot tell us whether the neural networks learned useful contextual associations.

## Where the gain comes from

Each training sample used the 32 largest absolute token-frequency differences between the original training labels and 234 Python development openings. No test labels entered the selection. The fixed correction adds the log development-to-training frequency ratio to those logits. The fitted version multiplies those changes by a single learned number. Bisection on the derivative of development loss over [0, 2] found mean strengths between 1.08 and 1.13 across the two training samples and architectures. Fitting beat fixed strength only on SciPy. The mixture updates equal starting weights on raw and fitted predictions from preceding labels.

The [Lean proof and derivation](BALANCE.md) give a useful accounting identity. The gain equals how well the edit aligns with the prediction error, minus the KL divergence from the original distribution to the new one. Here we measured both terms at each prefix. For radial on SciPy, alignment was 1239.91 and the KL cost was 413.61, leaving 826.30 millinats saved per total target. Outside the selected IDs, the contribution was **−284.40**. Raising probabilities for the selected tokens took probability away from other answers. Relative probabilities within the unedited set stayed fixed to numerical precision. The same pattern occurred on all three panels.

## How certain is the comparison?

The [frozen rule](PLAN.md) required positive effects in both training samples and orders, at least eight of nine starts, gains over one millinat and positive paired lower limits over both groups and starts. All six fitted-versus-raw contrasts passed. All nine starts agreed in each case. Against fixed strength, both SciPy comparisons passed and all nine starts favored the fixed correction on the other two collections.

| Panel | Modules / groups | Target bytes | Radial bits per byte, raw → fitted | Radial gain, group / start lower limits |
|---|---:|---:|---:|---:|
| SciPy | 312 / 22 | 93,480 | 5.171 → 4.574 | 826.30, 722.62 / 807.87 |
| SymPy | 503 / 42 | 165,050 | 4.650 → 4.266 | 581.73, 525.19 / 565.90 |
| pandas | 167 / 12 | 52,338 | 4.093 → 3.878 | 311.35, 202.40 / 294.91 |

Each opening contributed 150 targets. The largest pandas directory contributed 104 of 167 docstrings. Removing it left radial ahead of raw by 330.68 millinats and behind the fixed correction by 35.94. The groups and starts are resampled separately. The intervals are conditional on the two chosen training samples and have limited resolution for small groups.

## Audit and reproduction

The panels passed a [32-token overlap screen](INTAKE.md) against the original training and evaluation tensors and each other. This is an evaluation of new source files within related packages. It cannot establish broader language transfer, programming ability or an advantage specific to radial attention.

All 432 checkpoint hashes, 72 training traces and 16,848 development scores reproduced. Independent calculations from the measured alignment and KL terms matched all 12 gains and 24 lower limits. The equal-prior mixture stayed within log(2) extra nats per opening of the better fixed expert across all 70,704 scores. The 18 L4 tasks used 908 GPU seconds.

Use NumPy for `python analyze.py` and Matplotlib for `python chart.py`. The aggregate archives contain fit means by news sample, start, order, architecture and metric, plus grouped sums, sizes, byte totals and frequency baselines. The metric order is raw, fixed, fitted and mixture loss, unedited-token gain, alignment, KL, observed and model-expected logit changes and unedited-token fraction. The last field is printed per thousand. Run `python check.py` with PyTorch for synthetic checks. Replay requires the original pretraining arrays, installed source versions and tokenizer. [Training and evaluation](scale.py) · [Extraction](extract.py) · [Independent audit](verify.py) · [Source selection](intake.py)
