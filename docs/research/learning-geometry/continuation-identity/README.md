# Which token gets the probability?

A model can know how uncertain to be and still favor the wrong answer. We tested the distinction with a tiny decoder and a table of what followed two-token prefixes. We changed confidence while preserving the decoder's ranking. Then we preserved the table's confidence while changing the ranking. The latter intervention had a much larger effect on these examples.

[Try the two-token example](https://www.raulv.dev/KAM/results.html#continuation-identity) · [Controlled geometry](../uncertainty-distance/) · [Earlier publisher test](../carp-count/)

## How reliable is the reference?

Suppose eight documents share a prefix. If six continue with A and two with B, then 6×5 + 2×1 = 32 of the 8×7 ordered pairs of distinct documents agree. Agreement is 57.1%. A concentration estimate from one document would be meaningless for this question.

We required at least eight separate documents **in each half** of a reference collection per prefix. In groups matched on final token and training count, we ranked two prefixes by how often their continuations agreed. Ties received half credit. The two halves agreed on 72.7% of Reuters rankings and 77.1% of BillSum rankings.

| Reference | Documents screened in | Eligible prefixes | Pair comparisons | Final tokens |
|---|---:|---:|---:|---:|
| Reuters | 5,272 | 2,265 | 3,145 | 230 |
| BillSum | 10,271 | 16,887 | 98,645 | 1,000 |

These are previously studied collections with separate reference documents. We excluded the parent source rosters, duplicate full text, normalized titles and title families. We considered up to 2,048 pieces per document and retained at most one continuation per prefix per document. Queries intersecting exact 32-piece matches to fitting or calibration windows were excluded. Similar stories and recurring legislative language can remain. The training table uses slots, including deliberate repeats, while reference agreement uses distinct documents.

## Can the decoder make this distinction?

![How exposure changes the controlled geometry, and natural rankings using separate documents](evidence.png)

The controlled dot model's distance ranking rose from 50% at initialization to 72.5% after eight passes and 99.3% after 32. All six replays reproduced every training loss, saved prediction and final weight. Additional passes also change the optimization history, so the graph alone cannot separate data exposure from optimizer effects.

The natural task used [separate language models](../training-crossover/) with two temporary training branches, ordinary attention at evaluation and three paired starts. On isolated two-token inputs, the rankings were as follows.

| Predictor of agreement | Reuters | BillSum |
|---|---:|---:|
| Distance from group center | 51.7% | 48.9% |
| Distance from masked state | 52.5% | 48.9% |
| Lower forecast entropy | 51.9% | 51.0% |
| Linear probe on final state | 53.1% | 49.7% |
| Quadratic probe on final state | 52.5% | 50.1% |
| Training-slot agreement | **61.8%** | **54.8%** |

Direct training agreement cleared chance in both sources, with adjusted intervals [58.7%,64.9%] and [53.8%,55.7%]. Neither primary probe passed. We fitted probes to training statistics with entire terminal tokens held out and never used reference agreement for fitting. The result leaves other readouts and longer contexts open. It cannot establish that the decoder contains no information about uncertainty.

## Change confidence, then change identity

First we adjusted the decoder's inverse temperature by how much training agreement exceeded the mean for the matching group. A positive multiplier preserves every logit ranking. Over the best scalar temperature fitted on the earlier calibration windows, this saved 1.12 [−1.18,3.45] and 0.38 [−0.56,1.29] millinats per target. Neither interval excluded zero.

Then we averaged the decoder and Witten–Bell two-token count probabilities equally. The count table adds storage and access to training statistics. Test cases favor this intervention by requiring repeated prefixes. The table alone gave the highest point estimates of first-guess accuracy. The blend improved log loss over both ingredients on both sources.

| Predictor | Reuters perplexity ↓ | BillSum perplexity ↓ | Reuters top one | BillSum top one |
|---|---:|---:|---:|---:|
| Decoder | 224.96 | 107.71 | 8.93% | 18.80% |
| Counts | 88.06 | 90.17 | 31.43% | 29.97% |
| Equal blend | **68.58** | **54.61** | 30.64% | 29.84% |
| Blend with tables exchanged between eligible prefixes | 168.81 | 88.96 | 11.29% | 15.73% |
| Blend with observed-continuation swaps | 191.72 | 100.48 | 4.96% | 6.69% |
| Blend with background-only swaps | 68.93 | 54.71 | 30.74% | 29.93% |

For the last two rows, sort the vocabulary by one-token backoff probability, pair neighbors, then exchange their two-token probabilities. One intervention swaps pairs touching an observed continuation. The other swaps the remaining pairs. Every sorted probability vector was identical before and after, so **the table's entropy stayed fixed**. The resulting blend's entropy need not stay fixed. The two disjoint interventions' log-loss changes added exactly up to numerical tolerance on every target.

Swaps touching observed continuations cost 1.028 [0.879,1.186] and 0.610 [0.562,0.659] nats per target. They moved substantially more probability mass than the background swaps, with mean total variation 0.676 vs 0.019 on Reuters and 0.657 vs 0.027 on BillSum. This shows the particular allocation mattered. The intervention does not isolate an effect per unit of displaced mass or an internal decoder circuit.

## Reading the scores

The prediction test used 69,904 and 1,598,638 document-prefix observations respectively. We averaged within prefix, within equal-frequency group and then within final token, weighting terminal IDs equally. Perplexity is the exponential of this macro-averaged loss. It is **not comparable to full-document perplexity**. We used isolated pairs, not the original passage history. The scorecard records no spline or single-model pretraining win here.

Each interval conditions on the opened reference documents and uses 20,000 paired resamples of final tokens and, for neural comparisons, starts. We adjusted tails within each family of tests, including 14 primary reference contrasts, six direct statistics, eight probe contrasts, eight temperature contrasts, 14 blend comparisons and six label comparisons. Post hoc follow-ups need independent confirmation. We checked roster disjointness, unique document-prefix observations, 140 groups with a separate rank computation and 619 prefix types with direct log probabilities.

[Controlled trajectory](curve.csv) · [Reuters](wire.csv) · [BillSum](bill.csv) · [Reuters counts](wire-counts.csv) · [BillSum counts](bill-counts.csv) · [Probe results](probes.csv) · [Calibration](calibration.csv) · [Table exchange](order.csv) · [Label swaps](labels.csv) · [Plot](plot.py)

[Lean ranking and centering identities](Agreement.lean) · [Audit](Agreement.log) · [Permutation and loss identities](Labels.lean) · [Audit](Labels.log). The formal results cover algebra and invariance only. In the CSV files wire denotes Reuters, bill denotes BillSum, collision uses distinct-slot agreement, and saving is comparator loss minus the primary method's loss.
