# What does the model add beyond token frequency?

[Does each name keep its own value?](../doc-binding/README.md)

**Both attention rules extracted useful context on three new collections.** Adding the model to a development frequency table improved all nine starts. Giving it a different document’s prefix erased that benefit. A table that already knew the previous token was harder to improve. The neural adjustment helped PyTorch docstrings and increased average loss for scikit-learn and Matplotlib modules.

![Bits per byte with the right context, wrong context and local counts](context.png)

## The comparison

The [previous experiment](../tilt/README.md) corrected just 32 scores and lost to a frequency table. Here each model starts with the same full vocabulary frequencies. For token y at prefix h, let q be its development frequency, b its training frequency and p the model probability. The corrected distribution is proportional to

    q(y) × [p(y | h) / b(y)]^β.

If the model predicts a token four times as often as the training frequencies suggest, β = 0.4 multiplies its weight by about 1.74 before normalization. Setting β to zero recovers the table. We fitted this single number by minimizing loss on the same 234 Python standard-library openings used to estimate q. It ranged from 0.370 to 0.431. No test labels entered the fit.

A second table replaces q with Witten–Bell bigram probabilities. It combines the observed counts following the last token with the development frequencies, assigning one unit of backoff weight for every distinct observed continuation. Unseen contexts use q. We reused β without refitting. The resulting comparison asks whether the same adjustment works on top of a stronger baseline. It cannot isolate long-range memory because the neural contribution can reuse the last token.

## Perplexity on new sources

| Collection | Attention | Original | Frequency table | Table + model | Wrong prefix | Pair counts | Pairs + model |
|---|---|---:|---:|---:|---:|---:|---:|
| scikit-learn | Dot | 1254.67 | 465.97 | 284.72 | 670.46 | 190.70 | 204.58 |
| scikit-learn | Radial | 1199.65 | 465.97 | 283.41 | 670.87 | 190.70 | 203.91 |
| Matplotlib | Dot | 1428.24 | 409.15 | 282.58 | 586.95 | 165.87 | 199.44 |
| Matplotlib | Radial | 1371.42 | 409.15 | 281.59 | 589.04 | 165.87 | 199.48 |
| PyTorch docstrings | Dot | 410.00 | 332.35 | 174.59 | 457.57 | 163.92 | 153.61 |
| PyTorch docstrings | Radial | 417.57 | 332.35 | 172.37 | 462.40 | 163.92 | 152.36 |

We shifted documents by half the panel size while retaining the target, absolute position and prior. This also changes the most recent token. Gains over the table and the wrong prefix passed all [frozen tests](PLAN.md). The extension to pair counts passed only on docstrings. These results show a shared neural effect. We did not test a radial advantage over dot here.

## Where the conclusion changes

| Panel and grouping | Radial gain over table | Radial gain over wrong prefix | Radial gain over pairs | After removing largest group, gain over pairs |
|---|---:|---:|---:|---:|
| scikit-learn, 37 modules / 13 groups | 497.24 | 861.69 | −67.00 | +35.70 |
| Matplotlib, 116 modules / 76 groups | 373.62 | 738.05 | −184.52 | −145.62 |
| PyTorch, 512 docstrings / 44 groups | 656.55 | 986.79 | +73.13 | +74.92 |

Units are millinats saved per target. The first panel is sensitive to one directory. PyTorch’s radial gain over pairs had group and start lower limits of 53.28 and 69.25. Dot saved 64.96 with corresponding limits of 44.35 and 60.21. Group uncertainty for the wrong-prefix intervention conditions on the chosen reassignment. The comparison is limited to related Python packages and does not establish programming ability. The three earlier panels in the analysis are diagnostics only.

## Reproduction and checks

The [intake](INTAKE.md) used scikit-learn 1.9.1, Matplotlib 3.11.2 and PyTorch 2.10.0. Each example has 150 targets. We screened for 32-token overlaps with development, training and earlier panels. Sources were scored by the same 72 fitted models. Each saw 4,915,200 training targets in equal parts news and PubMed, with two news samples, nine starts and two orders.

All 432 parameter hashes and 16,848 development scores matched. Independent count calculations verified the unigram and bigram losses. A donor audit initially failed at 1e−7 nats. Moving a document into a different batch size changed its mean raw loss by at most 3.27e−7 across six panels. At equal batch size the scores matched exactly. The audit now checks equal sizes separately and allows 1e−6 for changed sizes. No decision threshold changed. All 18 primary estimates and 36 lower bounds were independently reproduced. The 18 L4 tasks used 963 GPU seconds.

Run `python analyze.py` for loss, perplexity, bits per byte and the paired tests. Run `python chart.py` for the figure and `python check.py` for the CPU fixture. The archives store fit means by sample, start, order, architecture and metric. Metric order is raw, frequency table, full-strength adjustment, fitted adjustment, donor, pair counts, adjusted pair counts and donor scored on its own labels. Anonymous group sums, target byte totals, group sizes and fitted weights are included. [Intake code](intake.py) · [Model](scale.py) · [Extraction](extract.py) · [Independent estimates](verify.py). Training and raw audits require the original tensors.
