# Learning when to copy lowered loss on all three opened panels

The learned gate beat calibrated one-token copy while reducing damage when the answer was absent from earlier text. All three seeds improved on both outcomes for Web, APNIC and DataCite. All six paired 95% intervals excluded zero. Repeat predictions improved too.

![A three-panel comparison of paired gains in overall, nonrepeat and repeat loss](gate.png)

## What changed

Both predictors use the same frozen decoder and the same earlier continuations. The baseline chooses how much to copy from four suffix-match bins. The learned gate also uses cues such as how concentrated the possible continuations are and how well they agree with the decoder. It changes only the copy weight. For both methods, fitting and calibration used disjoint Web hosts. Neither publisher supplied training or calibration targets.

| Opened panel | Targets | Loss with copy → gate, nats | Overall gain | Nonrepeat gain | Repeat gain |
|---|---:|---:|---:|---:|---:|
| Web · 64 hosts | 53,999 | 3.3996 → 3.3677 | 31.9 [28.6, 35.5] | 55.3 [49.9, 60.6] | 17.7 [10.8, 25.1] |
| APNIC · 44 dates | 68,510 | 3.4599 → 3.4218 | 38.0 [34.5, 41.9] | 38.6 [32.5, 44.2] | 37.6 [29.1, 46.7] |
| DataCite · 31 dates | 36,896 | 3.4631 → 3.4204 | 42.7 [38.0, 48.0] | 24.6 [14.4, 32.9] | 53.4 [42.4, 65.9] |

Gains are millinats saved per relevant target. Intervals use 24,000 paired whole-host or whole-date bootstrap draws per panel. Dropping any single group left all six primary gains positive. Intervals condition on three fitted decoders. The previous copy schedules, group counts, losses and mixture weights were reproduced before accepting results.

## Where the benefit came from

A nonrepeat is a target absent from the entire earlier bank, even if it appears in the ordinary prefix. Copy cannot put probability on that token. Its cost against the decoder alone is exactly −log(1 − copy weight). The learned gate reduced this cost by **34.3% on Web, 25.3% on APNIC and 16.4% on DataCite**.

| Panel | Nonrepeats | Penalty with copy → gate | Weight on nonrepeats | Weight on repeats |
|---|---:|---:|---:|---:|
| Web | 20,372 | 161.3 → 105.9 | 13.5% → 8.7% | 14.3% → 15.0% |
| APNIC | 26,370 | 152.7 → 114.1 | 12.8% → 9.1% | 14.2% → 16.0% |
| DataCite | 13,711 | 150.2 → 125.6 | 12.6% → 9.8% | 15.8% → 19.4% |

The gate never sees these outcomes at prediction time. They explain the results retrospectively. On Web, saving loss on nonrepeats contributed 20.9 of the 31.9 millinats per target. On DataCite, better repeat predictions contributed 33.6 of 42.7. DataCite's average memory weight actually rose from 14.6% to 15.8%.

A remaining failure concerns targets present in the bank but absent from the matching continuation slots. The gate hurt this subset relative to calibrated copy. Its contribution to overall loss was an extra 1.2, 2.7 and 3.2 millinats per target on Web, APNIC and DataCite, respectively.

## Evidence controls

For the two shams, freeze the learned gate and decoder, then swap only the token values returned by the one-token keys. The width shuffle preserves token widths at each slot. The rotation shifts values by half the bank. Both preserve the token histogram and memory weight. Correct values beat both swaps and no memory in every seed, with positive lower bounds in every panel.

| Comparator | Web gain | APNIC gain | DataCite gain |
|---|---:|---:|---:|
| No memory | 204.0 | 268.7 | 453.4 |
| Width shuffle | 257.6 | 348.2 | 531.9 |
| Half rotation | 312.7 | 392.1 | 593.2 |
| Uniformly scaled copy | 33.5 | 47.6 | 62.9 |
| Continuous four-bin fit | 29.3 | 37.3 | 44.3 |
| Gate without decoder features | 4.1 | 6.2 | 5.7 |

The width swap changed observed probabilities for 21.9%, 23.1% and 25.8% of predictions. Mean total variation between the two full predictive laws was 0.070, 0.086 and 0.105. Both swaps left nonrepeat predictions unchanged, as required. These interventions isolate the effect of assigning values given the intact gate.

Uniform scaling matched the learned gate's nonrepeat penalty on calibration. It protected nonrepeats more on the evaluation panels, especially DataCite, but lost enough repeat accuracy to increase overall loss versus both the gate and the original calibrated copy rule. The learned gate beat this control on overall loss for every seed and panel with positive lower bounds. Choosing the offset without a penalty limit produced the same fitted gates. The 80% calibration ceiling never bound, and it did not guarantee a 20% reduction on DataCite.

## Training and scope

![Loss reductions at three training checkpoints](gate-training.png)

Most of the overall advantage was visible after one epoch. Further training improved repeat predictions while some of the early protection on publisher nonrepeats diminished. The prespecified final epoch decided the comparison.

The [earlier ordinary-decoder check](ORDINARY.md) passed the same joint criteria on the same opened panels. This supports learning the copy weight for these decoders. The design fixes the retrieval rule and leaves unseen-source performance and end-to-end representation learning unresolved. No fresh test pool was opened.

[Derivation and design](METHOD.md) · [Aggregate scores, paired intervals and seed estimates](scores.json)
