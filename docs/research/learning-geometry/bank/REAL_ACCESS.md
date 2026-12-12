# When the student can read the older text

**The decoder adapted to an extra block of earlier text. We found little evidence that its original order helped.** On web, blocking the read after 32 updates increased log loss by 1.6830 millinats per target. Shuffling those same tokens cost only 0.0005. A student trained without the extra bank still performed better on all three panels. Adding the bank also failed to close the gap between the memory teacher and ordinary self-distillation.

![The web student sends 10.73 percent of final-layer attention to earlier text. Its gain over removal is 1.683 millinats and its gain over shuffling is 0.0005. The blend teacher remains behind self-distillation on all panels.](real-access.png)

## Why the controls matter

A model can become dependent on an input path without extracting the kind of information we intended. Imagine giving a student an additional page of the same book. We asked three questions.

* **Does the student use the page?** Block access after training. This changes the normalization of attention as well as removing the page.
* **Does word order help?** Reorder only the older tokens within equal byte-width classes. This leaves token counts, positions and length intact. The student can still exploit which tokens occur on the page.
* **Did the extra page improve learning?** Compare with the earlier students trained throughout without that access. This separates the cost of removing a familiar input from the value of training with it.

The strongest improvement over removal appeared on web tokens **absent** from the extra page. The gain there was +3.6754 [2.5698, 4.7343] millinats per miss across 20,372 positions. On the 33,627 present tokens the gain was +0.4759 [−0.3050, 1.2324] per hit. This pattern leaves a general change in attention allocation or the use of topic and token statistics plausible. It does not establish direct copying.

## Prediction quality at step 32

Perplexity is the exponential of mean next-token log loss, weighted by target count and averaged over the three seeds before exponentiating. Lower is better. The first row measures the original decoder before continuation. The other rows show how training and inference inputs change the result.

| Student and access | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Before continuation | 35.576 | 40.067 | 48.125 |
| Self, no access throughout | 35.799 | 40.441 | 48.302 |
| Self, original throughout | 35.822 | 40.495 | 48.413 |
| Self, trained on original, tested on shuffle | 35.822 | 40.496 | 48.410 |
| Self, trained on original, removed at test | 35.887 | 40.503 | 48.447 |
| Self, shuffled throughout | 35.824 | 40.497 | 48.413 |
| Blend, no access throughout | 35.861 | 40.550 | 48.372 |
| Blend, original throughout | 35.887 | 40.609 | 48.488 |
| Blend, trained on original, tested on shuffle | 35.887 | 40.610 | 48.485 |
| Blend, trained on original, removed at test | 35.947 | 40.611 | 48.516 |
| Blend, shuffled throughout | 35.888 | 40.611 | 48.488 |

## What can the student use at prediction time?

For each teacher, hold the weights of the student trained on real earlier text fixed. Positive gains in millinats per target favor the first condition. Brackets show paired 95% intervals. Original versus shuffled estimates sensitivity to the original order. Original versus removed includes any benefit of seeing the extra tokens at all. The first two gains differ by the shuffled versus removed gain before rounding.

| Comparison | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Blend, original vs shuffled | +0.0005 [−0.0259, +0.0281] | +0.0043 [−0.0289, +0.0379] | −0.0618 [−0.1163, −0.0108] |
| Blend, original vs removed | +1.6830 [+1.1227, +2.2137] | +0.0461 [−0.7841, +0.8687] | +0.5822 [−0.6938, +1.5851] |
| Blend, shuffled vs removed | +1.6825 [+1.1163, +2.2176] | +0.0419 [−0.7942, +0.8673] | +0.6440 [−0.5975, +1.6312] |
| Self, original vs shuffled | −0.0002 [−0.0263, +0.0271] | +0.0042 [−0.0288, +0.0377] | −0.0626 [−0.1176, −0.0112] |
| Self, original vs removed | +1.7995 [+1.2408, +2.3295] | +0.1792 [−0.6491, +1.0033] | +0.7137 [−0.6174, +1.7436] |
| Self, shuffled vs removed | +1.7997 [+1.2327, +2.3349] | +0.1749 [−0.6598, +1.0029] | +0.7763 [−0.5155, +1.7914] |

## Does access improve what the teacher conveys?

Here the student weights differ because the training conditions differ. A positive teaching gain means the blend student has lower log loss than the self student under matched training and evaluation inputs. The final three rows subtract an alternative teaching gain from the gain with the original text throughout.

| Comparison | Web | APNIC | DataCite |
|---|---:|---:|---:|
| Blend, original vs shuffled throughout | +0.0417 [+0.0130, +0.0709] | +0.0456 [+0.0121, +0.0795] | +0.0077 [−0.0551, +0.0617] |
| Blend, original vs no access throughout | −0.7151 [−1.0594, −0.3784] | −1.4530 [−1.7221, −1.1810] | −2.3821 [−2.8639, −1.9388] |
| Teaching gain with original text | −1.7952 [−2.0336, −1.5541] | −2.8076 [−3.0063, −2.6037] | −1.5400 [−2.3080, −0.1994] |
| Teaching gain after shuffling at test | −1.7960 [−2.0339, −1.5551] | −2.8077 [−3.0064, −2.6037] | −1.5408 [−2.3085, −0.2009] |
| Teaching gain with shuffled text | −1.8004 [−2.0383, −1.5594] | −2.8113 [−3.0098, −2.6075] | −1.5434 [−2.3112, −0.2037] |
| Teaching gain without access | −1.7265 [−1.9607, −1.4894] | −2.7041 [−2.9012, −2.5022] | −1.4434 [−2.1830, −0.1578] |
| Change vs shuffled throughout | +0.0051 [+0.0039, +0.0064] | +0.0036 [+0.0027, +0.0046] | +0.0035 [+0.0018, +0.0053] |
| Change vs shuffle at test | +0.0007 [−0.0001, +0.0016] | +0.0001 [−0.0006, +0.0008] | +0.0008 [−0.0005, +0.0021] |
| Change vs no access | −0.0688 [−0.0863, −0.0509] | −0.1036 [−0.1212, −0.0857] | −0.0965 [−0.1412, −0.0356] |

## What changed during training?

The web trajectory uses the blend student trained with earlier text in the original order. Attention is the measured fraction assigned to the added tokens, averaged over all six final-layer heads, targets and seeds. Each gain compares the original order with the indicated intervention on the same student.

| Updates | Mean attention | Gain over shuffle | Gain over removal |
|---|---:|---:|---:|
| 0 | 12.91% | −0.0382 [−0.1052, +0.0274] | −10.1959 [−11.1146, −9.3256] |
| 8 | 11.93% | −0.0212 [−0.0540, +0.0125] | −0.8944 [−1.5983, −0.2137] |
| 32 | 10.73% | +0.0005 [−0.0259, +0.0281] | +1.6830 [+1.1227, +2.2137] |

The paired change in the original-over-shuffled web gain from initialization to update 32 was +0.0387 [−0.0174, +0.0973] millinats per target.

## Decisions

All three prespecified claims failed at 32 updates.

* **Ordered access.** For the blend student, each of four web gains had to reach 0.1 millinats per target in every seed, with a positive lower bound and positive means on both publishers. The gain over removal met those criteria. The order intervention, original versus shuffled throughout and the comparison against training without access each missed at least one criterion.
* **Teaching benefit.** With the original text throughout, the blend had to clear the same rule against self. It lost on all three panels. On web targets missing from the added bank it lost 3.431 millinats per miss, above the allowed loss of one.
* **Specificity.** The blend’s advantage over self had to improve relative to shuffled training and inference, relative to shuffling only at inference, and relative to no access. Each change had to be positive in every web seed with positive lower bound and positive publisher means. Only the first change cleared these checks. Its absolute change was just 0.0051 millinats on web.

The [mathematical companion](ACCESS_GEOMETRY.md) explains why an attention fraction is insufficient to predict the benefit of the older values, and why a permutation must happen before the model constructs its key and value pairs.

## How we controlled the comparison

* All four students started from exactly the same step 8,832 decoder and independent copies of its AdamW state within each seed. Every student has 2,188,680 trainable parameters. The training target combines 75% observed next-token loss and 25% cross entropy against a fixed teacher. Self uses the frozen short-context decoder. Blend averages two memory readers that differ in their features for deciding how much to copy. Both teachers see their original, unmodified inputs in every training condition.
* Each arm consumed the same 32 previously opened Public Domain Review articles in publication order. The eight target windows from one article formed one update, with 31,081 total target positions. Earlier words could recur inside the article before the batch update. The training budget was identical across the four new arms. The historical no-access students used shorter attention matrices with the same examples and update counts.
* The ordinary prefix spans 509–512 bytes. The added bank spans 510–515 earlier bytes, with each added token at least 182 token positions behind any scored query. The extra segment uses negative byte positions and leaves the original segment’s positions unchanged. The first three layers isolate the two causal segments. The final layer can read the extra tokens, in addition to its ordinary 96 token positions and the sequence-start marker. The fixed score offset assigns 1/16 of the total attention to the bank under equal affinities, regardless of the number of older keys. The measured share depends on the model.
* The shuffle places the same token IDs in a different order within their original byte-width classes, preserving lengths, positions and histograms. Repeated IDs and singleton classes can keep their original token. One deterministic permutation per prefix is shared across seeds. Unusual syntax or byte sequences may affect the comparison. Removal blocks the older keys with a mask, which also changes attention normalization.
* All 1,622 windows passed the suffix alignment and order checks. At each update we checked full parameter gradients against backpropagation of the analytic logit derivative. The initial ordinary decoder and prior teaching objectives had to match their earlier receipts. No teacher is consulted at inference.
* Paired intervals resample 64 web hosts (53,999 targets), 44 APNIC dates (68,510) or 31 DataCite dates (36,896). Each of 24,000 PCG64 draws, seeded at 731952 per panel, keeps every arm, view, age and seed together. Target counts weight the sampled groups. The unadjusted 95% intervals condition on the three fitted seeds. All panels had prior development use. These exploratory comparisons cover a single access design and training horizon.

[Aggregate scores](ACCESS.safe.json) · [Arithmetic checks](access_analysis.py) · [Plot source](plot_access.py)

Use `python access_analysis.py` for the checks and `python plot_access.py` with NumPy and Matplotlib for the figure. Rebuilding the intervals requires private group records. In the aggregate, half denotes the equal blend. Suffixes identify training and test order, respectively. The prior rows are the archived no-access students.
