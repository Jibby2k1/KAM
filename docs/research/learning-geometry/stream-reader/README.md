# Changing confidence without changing either ranking

[Try the slider](https://www.raulv.dev/KAM/results.html#rank-switch)

A prefix divides the vocabulary into previously seen and unseen tokens. If group g has probability m and token scores x, give each token in the group probability

    m exp(b xᵢ) / Σⱼ exp(b xⱼ).

For any positive multiplier b, the sum is m. A higher score still means a higher probability inside that group. The winner across groups can change because the two groups have different normalizers.

In the example, two seen tokens have probabilities .31 and .29. One new token has .36 and the other 2,043 share .04. We vary only the new-token multiplier. For the leading new token, divide the numerator and denominator by .36 raised to b to get

    .40 / (1 + 2043 × (1 / 18387)^b).

It crosses .31 at b ≈ .902187. This construction illustrates a possibility. It does not estimate how often the event occurs on text.

## What information is available?

The [single-step reader](reader.py) receives the current token and the baseline decoder's raw logits for the next token. It maintains counts, the last token and the last 32 first-appearance indicators. It takes two vectors of 43 fitted coefficients and a positive global inverse temperature. The coefficients include standardization statistics. It needs no feedback network at inference. The original training procedure used both networks to fit the reader on separate windows.

The reference implementation is for the fixed 2,046-token, 150-position setting. Use a new reader at each window boundary. The history features summarize distinct tokens, repetition, recent novelty and position. The score features are log group size, entropy, peak probability, score variance and log group probability. A clipped linear prediction chooses b for each group from these inputs. Group masses come from raw logits. Conditional scores use the baseline calibration before multiplication by b.

## Checks

* [Lean](Reader.lean) checks five finite statements about normalization, order and loss under the stated positivity assumptions. [Audit](Reader.log).
* The stand-alone implementation matched the batch calculation on 1,800 synthetic next-token predictions under two initialized decoders. Scale discrepancies were below 5 × 10⁻¹⁶. Suffix changes at eight cuts left earlier logits unchanged. Replacing the batch projection outputs and diagnostics with NaNs after fitting left the reader's predictions unchanged. These were implementation checks using synthetic inputs. [Numerical log](check.log).
* [Constructed crossing](topchoice.py) uses the actual reader. [Output](topchoice.log). [Slider code](rank-switch.js) and [independent calculation](test_ui.js) cover all settings and reset.

These checks establish what the transformation can change. Predictive improvement requires a separate held comparison.
