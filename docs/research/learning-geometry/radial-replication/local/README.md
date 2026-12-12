# When should a decoder combine nearby pieces?

**A simple rule for when to mix helped both decoders.** With two pieces, mixing everywhere improved loss over raw input on all four panels. Applying exactly the same operation only when the fragment detector fired improved it again in every paired start on every panel. We saw no consistent benefit from extending the mixture further back or giving each older piece a distinct shift.

![Local context comparisons for dot and radial decoders](local.png)

Consider the dot reader. At the 1,041,263 positions where the detector stayed off, mixing two pieces everywhere cost 0.0836 nats per target relative to raw. With the detector, the model saved 0.0670 there. At length two, both helped substantially. The detector changes training and prior context, so this comparison cannot isolate the effect of flipping one decision at inference.

This distinction also matters for the metric. On PubMed, switching from always mixing two to selective mixing reduced dot perplexity from 46.71 to 44.05 while top-one accuracy fell from 29.11% to 28.13%. A model can assign more probability to the right answers on average in log space yet rank fewer of them first.

The fixed two-piece transformation has an exact inverse on embedding prefixes. [Work through the inverse and the information argument](THEORY.md). The result shows how access can improve with the same available information. The data-dependent gate is a separate intervention. We have yet to isolate the effect of respecting word boundaries from that of simply mixing less often. These results support a shared representation change at this training budget. They do not establish a radial advantage.

## How to read the comparisons

For the same width-192 two-layer decoder, each input supplies a single vector per token. Position embeddings are added afterward. A shift rolls embedding coordinates by 38 places per lag. We divide each sum by the square root of the number of vectors. No parameters were added.

- **Raw** uses just the current embedding at this position. The decoder can attend to previous positions.
- **Fragment** includes up to four preceding alphabetic pieces in a contiguous run. See the [original rule and earlier-piece control](../pieces/README.md).
- **Fixed 2 and Fixed 3** always combine the current piece and the preceding one or two pieces, including across spaces and punctuation. At the start of a sequence we use what is available.
- **Gated 2** combines the current and preceding pieces only where Fragment fires. Its comparison with Fixed 2 isolates the decision to mix. Its comparison with Fragment isolates how much history to include given that decision.
- **Unordered history** uses the same pieces as Fragment, shifting every preceding piece by 38. Only the local sum loses their relative order. The full input sequence remains ordered.
- **Length cue** rotates the current vector by 38 times the number of eligible preceding pieces. This exposes a length-dependent transformation without adding the previous vectors. The rotation may make the current token harder to identify.

### Design and uncertainty

All 108 fits use the original nine starts per decoder and one training order over 4,915,200 next-token targets. The Fragment arm repeats the earlier run. We reuse the paired Raw predictions from the previous experiment. Each model predicts 614,400 targets each for news and PubMed, and 307,200 each for XSum and arXiv. Training used only news and PubMed. These evaluation panels were already open. The setup matches training targets and model size, with some extra input operations.

Each entry below is the reference loss minus the candidate loss, in nats per token. Positive favors the candidate. The intervals resample paired starts and 64 contiguous article blocks per panel. We use 20,000 draws and a two-sided Bonferroni adjustment for 64 contrasts. The extreme endpoints use about eight draws per tail, so small differences near zero warrant caution. The [plan](PLAN.md) also requires eight of nine starts to improve on each panel.

| Decoder | Candidate over reference | News | PubMed | XSum | arXiv |
|---|---|---:|---:|---:|---:|
| Dot | Fixed 2 over Raw | +0.1217 [+0.0798, +0.1812] | +0.3129 [+0.3048, +0.3217] | +0.0761 [+0.0395, +0.1295] | +0.1364 [+0.1089, +0.1649] |
| Dot | Fixed 3 over Raw | -0.1945 [-0.2289, -0.1537] | +0.0587 [+0.0498, +0.0680] | -0.2134 [-0.2520, -0.1813] | -0.1319 [-0.1577, -0.1086] |
| Dot | Gated 2 over Fixed 2 | +0.1869 [+0.1354, +0.2242] | +0.0586 [+0.0541, +0.0635] | +0.1868 [+0.1395, +0.2218] | +0.1032 [+0.0873, +0.1210] |
| Dot | Fragment over Gated 2 | -0.0051 [-0.0206, +0.0056] | -0.0139 [-0.0159, -0.0117] | -0.0131 [-0.0315, +0.0015] | -0.0354 [-0.0657, -0.0031] |
| Dot | Fragment over Unordered history | -0.0115 [-0.0301, +0.0035] | -0.0101 [-0.0124, -0.0079] | -0.0125 [-0.0261, +0.0006] | -0.0215 [-0.0460, +0.0089] |
| Dot | Fragment over Length cue | +0.2210 [+0.1968, +0.2459] | +0.2383 [+0.2319, +0.2444] | +0.1804 [+0.1545, +0.2122] | +0.1486 [+0.0913, +0.2052] |
| Dot | Fragment over Fixed 2 | +0.1818 [+0.1289, +0.2200] | +0.0447 [+0.0401, +0.0497] | +0.1737 [+0.1271, +0.2108] | +0.0678 [+0.0321, +0.1028] |
| Dot | Fragment over Fixed 3 | +0.4980 [+0.4713, +0.5241] | +0.2989 [+0.2915, +0.3068] | +0.4632 [+0.4375, +0.4902] | +0.3361 [+0.3003, +0.3688] |
| Radial | Fixed 2 over Raw | +0.1065 [+0.0694, +0.1389] | +0.2980 [+0.2887, +0.3070] | +0.0654 [+0.0188, +0.1044] | +0.1351 [+0.1101, +0.1589] |
| Radial | Fixed 3 over Raw | -0.2239 [-0.2468, -0.2028] | +0.0413 [+0.0328, +0.0500] | -0.2461 [-0.2672, -0.2232] | -0.1394 [-0.1624, -0.1162] |
| Radial | Gated 2 over Fixed 2 | +0.1999 [+0.1822, +0.2289] | +0.0634 [+0.0575, +0.0696] | +0.1977 [+0.1698, +0.2350] | +0.0989 [+0.0721, +0.1219] |
| Radial | Fragment over Gated 2 | -0.0142 [-0.0341, +0.0008] | -0.0149 [-0.0180, -0.0120] | -0.0202 [-0.0435, -0.0051] | -0.0354 [-0.0659, -0.0061] |
| Radial | Fragment over Unordered history | -0.0111 [-0.0270, +0.0016] | -0.0093 [-0.0113, -0.0074] | -0.0145 [-0.0279, -0.0049] | -0.0253 [-0.0582, +0.0064] |
| Radial | Fragment over Length cue | +0.2126 [+0.1920, +0.2303] | +0.2318 [+0.2261, +0.2377] | +0.1734 [+0.1611, +0.1845] | +0.1473 [+0.0859, +0.2015] |
| Radial | Fragment over Fixed 2 | +0.1857 [+0.1549, +0.2210] | +0.0485 [+0.0423, +0.0557] | +0.1775 [+0.1348, +0.2188] | +0.0635 [+0.0137, +0.1082] |
| Radial | Fragment over Fixed 3 | +0.5162 [+0.4915, +0.5398] | +0.3052 [+0.2977, +0.3124] | +0.4890 [+0.4673, +0.5089] | +0.3380 [+0.2994, +0.3705] |

## Next-token scores

Each cell gives negative log likelihood in nats, perplexity and top-one accuracy.

| Decoder | Input | News | PubMed | XSum | arXiv |
|---|---|---:|---:|---:|---:|
| Dot | Raw | 5.0505 / 156.10 / 10.26% | 4.1568 / 63.87 / 20.80% | 5.3724 / 215.38 / 9.90% | 5.3118 / 202.71 / 12.07% |
| Dot | Fragment | 4.7471 / 115.24 / 16.17% | 3.7992 / 44.66 / 28.35% | 5.1227 / 167.79 / 14.79% | 5.1076 / 165.27 / 16.27% |
| Dot | Fixed 2 | 4.9289 / 138.22 / 15.76% | 3.8439 / 46.71 / 29.11% | 5.2963 / 199.61 / 14.41% | 5.1754 / 176.86 / 16.42% |
| Dot | Fixed 3 | 5.2450 / 189.62 / 13.43% | 4.0981 / 60.22 / 26.82% | 5.5858 / 266.62 / 12.29% | 5.4437 / 231.30 / 14.18% |
| Dot | Gated 2 | 4.7419 / 114.66 / 15.96% | 3.7853 / 44.05 / 28.13% | 5.1096 / 165.60 / 14.65% | 5.0722 / 159.53 / 16.30% |
| Dot | Unordered history | 4.7356 / 113.93 / 16.13% | 3.7891 / 44.21 / 28.43% | 5.1102 / 165.70 / 14.78% | 5.0861 / 161.77 / 16.29% |
| Dot | Length cue | 4.9681 / 143.75 / 11.98% | 4.0375 / 56.69 / 23.27% | 5.3031 / 200.95 / 11.28% | 5.2562 / 191.76 / 13.05% |
| Radial | Raw | 5.0158 / 150.78 / 10.78% | 4.1388 / 62.73 / 21.18% | 5.3472 / 210.03 / 10.27% | 5.3036 / 201.05 / 12.21% |
| Radial | Fragment | 4.7236 / 112.57 / 16.50% | 3.7923 / 44.36 / 28.45% | 5.1044 / 164.74 / 14.99% | 5.1049 / 164.83 / 16.31% |
| Radial | Fixed 2 | 4.9093 / 135.55 / 16.07% | 3.8408 / 46.56 / 29.16% | 5.2818 / 196.73 / 14.61% | 5.1684 / 175.64 / 16.44% |
| Radial | Fixed 3 | 5.2398 / 188.62 / 13.60% | 4.0975 / 60.19 / 26.84% | 5.5934 / 268.64 / 12.33% | 5.4429 / 231.11 / 14.19% |
| Radial | Gated 2 | 4.7094 / 110.98 / 16.39% | 3.7774 / 43.70 / 28.26% | 5.0841 / 161.44 / 14.93% | 5.0695 / 159.10 / 16.32% |
| Radial | Unordered history | 4.7125 / 111.33 / 16.47% | 3.7830 / 43.95 / 28.52% | 5.0898 / 162.36 / 15.03% | 5.0797 / 160.72 / 16.30% |
| Radial | Length cue | 4.9362 / 139.23 / 12.52% | 4.0241 / 55.93 / 23.56% | 5.2778 / 195.93 / 11.74% | 5.2522 / 190.98 / 13.18% |

## Which positions account for the difference?

These descriptive means pool targets over all four datasets, weighted by position count. Length zero means the original fragment rule did not fire. Each column gives loss saved relative to Raw, in nats per token. The effect at one position can include changes to earlier context and training.

| Decoder | Input | Length 0 (1,041,263) | Length 2 (419,759) | Length 3 (236,250) | Length 4 (98,691) | Length 5 (47,237) |
|---|---|---:|---:|---:|---:|---:|
| Dot | Fragment | +0.0594 | +0.7989 | +0.5347 | +0.1961 | +0.0566 |
| Dot | Fixed 2 | -0.0836 | +0.6944 | +0.4187 | +0.1967 | +0.2013 |
| Dot | Fixed 3 | -0.3903 | +0.2932 | +0.3458 | +0.0804 | +0.0880 |
| Dot | Gated 2 | +0.0670 | +0.7991 | +0.5195 | +0.3052 | +0.2991 |
| Dot | Unordered history | +0.0624 | +0.8053 | +0.5685 | +0.2481 | +0.1583 |
| Dot | Length cue | +0.0583 | +0.1485 | +0.1395 | +0.0536 | +0.0215 |
| Radial | Fragment | +0.0590 | +0.7740 | +0.5134 | +0.1834 | +0.0492 |
| Radial | Fixed 2 | -0.0880 | +0.6702 | +0.3987 | +0.1777 | +0.1855 |
| Radial | Fixed 3 | -0.4058 | +0.2618 | +0.3130 | +0.0505 | +0.0647 |
| Radial | Gated 2 | +0.0696 | +0.7806 | +0.5059 | +0.2978 | +0.2968 |
| Radial | Unordered history | +0.0623 | +0.7827 | +0.5480 | +0.2335 | +0.1457 |
| Radial | Length cue | +0.0570 | +0.1436 | +0.1332 | +0.0450 | +0.0204 |

## Replay and checks

The [audit](audit.log) checks that all pooled checkpoint hashes, gradient norms, training losses and per-token predictions match the original 18 pooled fits. It also checks that the original raw and pooled block totals agree. The [fixture](fixture.py) checks each input rule and gradients on CPU, including invariance to edits to future tokens. See [results by start count](results.log).

Run `python analyze.py`, `python audit_bounds.py` and `python plot.py` in this directory with NumPy and Matplotlib. The aggregate contains loss and accuracy sums ordered by decoder, seed, input, source, fragment length (0, 2, 3, 4, 5), article block and metric. The independent calculation uses integer resampling counts on block totals. Training and extraction require the original private tokenizer, article tensors, masks and job receipts. Only aggregates are distributed here.
