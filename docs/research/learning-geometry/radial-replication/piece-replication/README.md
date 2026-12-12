# A one-bit timing signal helps on new scientific articles

**Both dot and radial decoders replicated the arXiv improvement against two controls. The broader claim failed on XSum.** The marker tells the model when the spelling rule has combined adjacent pieces, something it could in principle deduce from the token prefix. The intervention adds 192 trainable values to the original 1,711,806. On arXiv, perplexity fell about 1.4% in each decoder while top-one accuracy moved by about 0.04 percentage points.

![Loss savings and removal on additional articles](replication.png)

## Next-token prediction

Each ratio on the right counts favorable training starts. Both the adjusted lower bound and the eight-of-nine consistency requirement must pass. Positive savings favor the real marker, in millinats per target.

| Model | PPL base / shuffled / marked | Top one % base / marked | Saving vs base | Saving vs shuffled |
|---|---|---|---|---|
| Dot · XSum | 165.61 / 165.19 / 163.94 | 14.533 / 14.559 | 10.11 [2.94, 16.31] · 7/9 | 7.57 [1.53, 12.97] · 7/9 |
| Dot · arXiv | 155.69 / 155.66 / 153.48 | 16.426 / 16.466 | **14.30 [5.17, 20.39] · 8/9** | **14.13 [5.22, 20.34] · 8/9** |
| Radial · XSum | 161.46 / 161.73 / 160.70 | 14.820 / 14.806 | 4.76 [-2.02, 9.97] · 8/9 | **6.41 [1.45, 12.16] · 8/9** |
| Radial · arXiv | 155.22 / 155.19 / 153.13 | 16.470 / 16.507 | **13.56 [6.29, 18.74] · 8/9** | **13.42 [6.64, 17.92] · 8/9** |

## What remains when the marker disappears?

| Model | Removal cost | Gain left | Extra cost vs shuffled on shared subset |
|---|---|---|---|
| Dot · XSum | -0.57 [-2.40, 0.49] · 4/9 | **8.56 [2.31, 14.66] · 8/9** | -0.80 [-2.40, 0.25] · 3/9 |
| Dot · arXiv | **4.45 [2.11, 7.30] · 9/9** | **14.57 [3.07, 26.48] · 8/9** | **3.82 [1.63, 6.43] · 9/9** |
| Radial · XSum | -0.43 [-1.58, 0.62] · 4/9 | 5.05 [-2.57, 9.73] · 8/9 | -0.61 [-1.58, 0.32] · 2/9 |
| Radial · arXiv | **4.61 [2.06, 7.28] · 9/9** | **14.13 [4.25, 23.13] · 8/9** | **4.08 [2.08, 6.25] · 9/9** |

On arXiv, after excluding positions that were marked now or one step earlier, 14.57 of the original 19.03 millinats remained for dot and 14.13 of 18.74 for radial. That is 76.6% and 75.4% of the mean gains. This is consistent with a lasting change in the trained weights. Removing older signals also caused more damage than removing shuffled signals, with positive differences in every start on this panel. Both mechanisms passed the registered arXiv test.

**Keep the signal at inference for the marked model.** Across all targets on arXiv, removing every marker cost 32.68 and 32.77 millinats respectively, more than the original benefit. On XSum removal cost 20.67 and 21.09. These full-removal means are descriptive. Removing the signal can take the trained model away from familiar inputs.

The real and shuffled indicators coincided at 51.99% of XSum positions and 51.69% of arXiv positions. No evaluation row reproduced the complete real pattern. These are diagnostic controls, not additional independent sources or new training seeds. We cannot claim a radial-specific benefit.

## What changed in this replication?

The [previous study](../piece-acquisition/flag/REPORT.md) marked each mixed input by adding one learned 192-dimensional vector. It beat an equal-capacity control on scientific articles. But the control randomized each position independently and destroyed the runs of consecutive marks.

Here we assign a complete pattern of marks from another window in the same source, without allowing any row to keep its own index. This preserves the distribution of run lengths and the exact number of active indicators at each position. It breaks the pairing with the recipient text. Coincidental matches can still occur. This shuffled control uses only binary patterns and serves as an offline diagnostic.

We scored the first 150 targets in each of 2,048 further XSum articles and 2,048 further arXiv articles. These are new articles within previously studied sources. We reused nine training starts and the original training stream. We checked the first 151 tokens for shared 32-token spans against the frozen training and evaluation reference bank, including the earlier timing panels, and screened article digests and XSum IDs. This screen does not ensure independence of related articles or rule out shorter overlaps.

Positive savings favor the real marker. The tables report millinats per target, simultaneous intervals and favorable starts. Bold contrasts cleared both requirements, a positive lower bound and at least eight positive starts. Each panel had 307,200 targets per start. Perplexity exponentiates the mean loss. Family coverage targets 95% across 20 two-sided contrasts using 60,000 paired resamples over starts and 64 contiguous blocks of 32 windows.

For the removal comparison we focus on positions where the current and immediately preceding indicators are off. At these positions removing every indicator can affect predictions only through older history. Gain left compares the baseline against the marked model after removal, so both see the same input rule. The last column further requires both shuffled indicators to be off, then subtracts the shuffled removal cost. The removal may produce unfamiliar inputs. No conclusion here identifies an individual circuit or proves a benefit specific to radial attention.

[Protocol](PLAN.md) · [Admission criteria](INTAKE.md) · [Loss and accuracy](scores.csv) · [Simultaneous and descriptive comparisons](contrasts.csv) · [Checks](checks.log)

## Audit

Six HPG tasks used 705 L4 seconds. The baseline and real-marker fits reproduced the prior 36 training traces. A separate calculation from the block sums matched all 20 simultaneous intervals. The original collection check expected private admission records on HPG, so we verified those files locally against the same frozen SHA-256 manifest and checked training outputs on HPG. We also corrected a digest check that compared the indicator model with an initialization lacking its 192 zero entries. We compared like-for-like initializations for both indicator arms before inference statistics. Neither correction changed training, selection, outcomes or statistical criteria.

The aggregate files include [coincidence rates](coincidence.csv). Run `python3 tables.py` to reproduce the tables and `python3 figure.py` with Matplotlib and NumPy for the figure. Raw articles and per-block training receipts remain private.
