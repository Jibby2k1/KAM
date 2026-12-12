# When the longest match throws away the right word

**A fixed blend of short and long matches captured 90% of the gain over one-token copy on a new publisher.** A decision based on how much the two matches disagree improved the result a little further. All nine planned comparisons passed. The reader uses earlier text from the same paper. Decoder weights and retrieval settings stayed frozen.

![On matches where a long key drops the correct continuation, blending recovers most of the loss. Adaptive blending also beats a fixed blend and shams.](joss.png)

[Source, admission and date correction](SOURCES.md) · [Aggregate results](scores.json) · [Figure and numerical checks](figure.py) · [Original model and derivation](../backoff/README.md)

## Which part of memory helped?

Consider a paper that uses both “the package” and “the method.” After “using the”, a longer match might bring back only “package”. If “method” is next, the shorter match still has something useful to say.

The comparison holds total memory weight $a$ fixed at each prefix while varying the share $u$ given to a longer match. For decoder $p$, one-token copy $C$ and longer lookup $L$ the forecast is

$$q(t)=(1-a)p(t)+a[(1-u)C(t)+uL(t)].$$

Copy averages the continuations after the latest token in an earlier bank, falling back to all slots if there is no match. The long rule uses the best exact suffix match up to four tokens. The adaptive rule uses the match length, number of winning slots and disagreement between the two memory distributions, measured by total variation. The disagreement feature splits at one half. All tables were fitted on earlier Web data. This is a small table lookup with a frozen decoder, independent of the nonlinear query experiments.

On 13,402 targets the long rule increased memory probability for the correct token. It earned 57.91 millinats per total target there. On 11,586 others it removed that token from the memory vote and cost 54.72. Blending reduced the loss on those exclusions to 10.69 while retaining 42.36 of the reward on boosted tokens. Including 223 diminished votes, the net savings over copy were **3.05 for the long rule and 31.54 for the adaptive blend**. These categories describe the outcomes after evaluation. The reader only sees the prefix.

## How well did the frozen reader transfer?

Three step-8,832 decoders each predicted the same 306,649 targets in 2,567 windows from 227 technical articles. We averaged natural log loss over the three fits and exponentiated it to get token perplexity. Lower is better. Hit and miss columns are conditional mean losses in nats. A hit means the token appeared anywhere in the earlier bank, even if it was absent from the selected slots.

| Method | NLL | Perplexity | Hit NLL | Miss NLL |
|---|---:|---:|---:|---:|
| Frozen decoder | 3.89566 | 49.189 | 2.5754 | 5.9654 |
| One-token copy | 3.60536 | 36.795 | 2.0095 | 6.1072 |
| Long only | 3.60231 | 36.683 | 2.0045 | 6.1072 |
| Long, original weight | 3.61202 | 37.041 | 2.0519 | 6.0579 |
| Copy, original long weight | 3.62602 | 37.563 | 2.0748 | 6.0579 |
| Fixed blend | 3.57686 | 35.761 | 1.9629 | 6.1072 |
| Length only | 3.57651 | 35.749 | 1.9623 | 6.1072 |
| Length and count | 3.57642 | 35.745 | 1.9621 | 6.1072 |
| Adaptive blend | 3.57381 | 35.652 | 1.9579 | 6.1072 |
| Random routing | 3.57855 | 35.821 | 1.9656 | 6.1072 |
| Rotated slots | 3.63438 | 37.878 | 2.0571 | 6.1072 |

The main schedule placed 13.59% on memory on average. The original long-key schedule placed 9.34%. The two distributions differed on 51,577 prefixes. If a token is absent from the bank then $C(t)=L(t)=0$, so the extra loss against the decoder is exactly $-\log(1-a)$. Across 119,424 misses the main rules all paid about 0.142 nats per miss. All of the gain over copy came from the 187,225 hits, averaging 51.67 millinats per hit. The new rule cannot repair an absent answer at fixed memory weight.

The 3.05 millinats saved by adapting the fraction rather than holding it fixed split into 2.22 on boosted tokens, 0.90 on exclusions and −0.07 on diminished votes. These contributions use the full target denominator. An independent dictionary implementation reproduced all prefix counts. Direct resampling reproduced the numerical results within 6 × 10⁻¹³. Both checks use the same decoder predictions.

## Nine tests with a shared decision rule

A gain is comparator loss minus candidate loss, in millinats per target. We resampled whole publication dates jointly across models, carrying all three seeds and recomputing the token denominator. Intervals use 24,000 paired bootstrap draws with Bonferroni tails of 0.025/9 and a 95% family target, conditional on these fits.

| Candidate | Comparator | Mean gain | Adjusted interval | Smallest seed gain |
|---|---|---:|---:|---:|
| Adaptive blend | One-token copy | 31.54 | [28.31, 35.11] | 31.03 |
| Adaptive blend | Long only | 28.50 | [26.07, 30.94] | 26.48 |
| Adaptive blend | Long, original weight | 38.21 | [35.05, 41.44] | 36.64 |
| Adaptive blend | Fixed blend | 3.05 | [2.68, 3.42] | 2.74 |
| Adaptive blend | Random routing | 4.73 | [4.25, 5.23] | 4.27 |
| Adaptive blend | Rotated slots | 60.57 | [55.84, 65.62] | 59.56 |
| Adaptive blend | Length and count | 2.60 | [2.26, 2.95] | 2.44 |
| Fixed blend | One-token copy | 28.49 | [25.31, 32.00] | 28.27 |
| Fixed blend | Long only | 25.45 | [22.98, 27.94] | 23.73 |

Each adaptive comparison required at least 0.1 millinats in every seed and each fixed blend comparison required a strictly positive gain in every seed. All adjusted lower limits had to exceed zero. The adaptive rule also had to beat the frozen decoder on average and match copy's absence penalty within 1e−8 millinats per miss per seed. All passed. The fixed blend captured 28.49 of 31.54 millinats over copy. Random routing draws a fraction from the fitted distribution within a length class using the prefix alone. The slot control rotates the long-match weights within the eligible one-token slots.

## What could distort the result?

* **Source selection.** The initial date check failed. Only 22 of 239 papers remained eligible when the procedure treated a manuscript field as a publication date. Before scoring, the [amended procedure](SOURCES.md) checked the same roster against the journal's deposited publication dates. The preselected roster, other filters and outcome rules stayed fixed. The resulting 227 publication dates span 12 months and 211 connected bylines. This is a prospective test with amended metadata admission.
* **Repeated context.** Earlier passages can enter the context of later windows. Using just the first window per paper left 27,096 targets. The adaptive gain over a constant was 2.58 [1.01, 3.77]. Resampling authors connected by byline or whole months also preserved the direction. These are sensitivity checks. Twelve months provide little precision about across-year variation.
* **Leakage and replay.** The three decoders and optimizer hashes matched the originals. Every earlier panel score replayed exactly. Checks changed masked labels and future tokens without changing earlier predictions or routing. Historical checks covered 43 recorded data roles. They cannot rule out all undocumented overlap.
* **Scope.** Technical writing contains recurring package names and sometimes inline code. The evidence supports this frozen memory reader on this publisher. It leaves open whether joint pretraining or a nonlinear KAM query beats matched dot attention.

The [aggregate file](scores.json) includes all primary and sensitivity results, nominal and adjusted intervals, seed values, confidence bins, memory contributions and agreement rates. Run `python3 figure.py` with NumPy and Matplotlib to regenerate the figure and check the decompositions and nine decisions from those summaries. The source prose and per-article predictions are excluded.
