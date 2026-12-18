# When a weaker predictor helps

[Try the two-outcome experiment](https://www.raulv.dev/KAM/trust.html) · [Benchmark table](../../BENCHMARKS.md) · [Full scores](scores.csv) · [All contrasts](contrasts.csv) · [Context coverage](coverage.csv)

Imagine an editor who usually guesses the next letter better than a colleague. The colleague may still be useful if they spot something the editor missed. **Can we learn when to take the suggestion?**

We gave a small neural language model and a count-based predictor the same short prefixes. On two new project sites, the neural model lost by itself. A rule that mixed its suggestions into the stronger forecast reduced average surprise on both sites. The evidence for why the rule works is more limited. Simple cues explained much of the difference. The extra value of distribution shape cleared our test on one site.

![Savings and adjusted intervals for adding the neural forecast, comparing trust rules and changing earlier context](transfer.svg)

## A score and a decision can disagree

Imagine predicting the letter A with probability 0.51. Another reader raises it to 0.75. When A occurs, the top choice stays the same, while the loss falls by about 0.56 bit. When the other outcome occurs in this binary example, the same change costs about 0.97 bit. A helpful rule must take both possibilities into account.

On Electron, the average surprise fell from 2.24526 to 2.22963 bits per sampled byte even though accuracy went from 56.54% to 56.46%. On Creative Commons Open Source it fell from 2.12579 to 2.10273 and accuracy rose from 57.20% to 57.60%. These are modest changes. Accuracy and Brier scores are descriptive. Each loss is the negative base-two logarithm of the probability assigned to the observed byte.

| Mean bits per sampled byte | Electron | Creative Commons Open Source |
|---|---:|---:|
| Neural reader alone | 2.76291 | 2.54638 |
| Five-byte counts alone | 2.51077 | 2.25203 |
| Counts smoothed with token frequencies | 2.24526 | 2.12579 |
| Add a fixed share of the neural reader | 2.23999 | 2.12106 |
| Let simple cues choose the share | 2.23131 | 2.10652 |
| Include concentration and overlap | 2.23026 | 2.10418 |
| Include Shannon entropies and divergence | 2.22963 | 2.10273 |
| Predict alignment with the error instead | 2.23074 | 2.10027 |
| Add the hidden state to alignment | 2.23120 | 2.10153 |

The entropy blend put about 24% of its weight on the neural forecast on average. The fixed blend put about 4% there. A difference from the fixed blend can reflect both a change in the average weight and variation between examples. Superiority to the fixed blend cleared the test only on Creative Commons. The two new sites therefore support a useful combination. They leave the need for adaptive weighting across sites unresolved.

## What does information theory contribute?

For a forecast over bytes, the chance that two independent draws agree tells us about concentration. Its negative base-two logarithm is order-two Rényi entropy. The chance that one draw from each forecast agrees tells us how much they overlap. Two perfectly confident forecasts can concentrate all their mass on different letters.

Write the smoothed forecast as $S$ and the neural proposal as $M$. The three chances are $S\cdot S$, $M\cdot M$ and $S\cdot M$. Together they give the squared distance between the forecasts.

$$B=\|M-S\|^2=S\cdot S+M\cdot M-2S\cdot M.$$

Let $Y$ put unit mass on the observed byte. A fraction $a$ of the proposed move changes the forecast to $S+a(M-S)$. Expanding the full multiclass Brier score gives the saving

$$\|Y-S\|^2-\|Y-S-a(M-S)\|^2=2a\underbrace{\langle Y-S,M-S\rangle}_{A}-a^2 B.$$

We know the size of the move, $B$, at prediction time. We can only estimate whether it points toward the eventual answer, $A$. That distinction motivates a learned alignment rule. The distributional approach draws on [Erdoğmuş and Príncipe’s account of information theoretic learning](https://www1.ece.neu.edu/~erdogmus/publications/J043_SPM_ITLreview.pdf). The quadratic features here are exact sums over 256 outcomes. We fit the main gates by likelihood. No kernel bandwidth or error-entropy objective is involved in this comparison.

For a collection of examples sharing a weight, the best squared-score weight in hindsight is the sum of the alignments divided by the sum of the squared distances, clipped to the unit interval. When the denominator vanishes all the proposals agree with the baseline. If different groups need different weights, a single compromise can lose. A learned rule can also lose its advantage if it estimates alignment poorly. [Potential.lean](Potential.lean) and [Refine.lean](Refine.lean) verify these finite squared-score statements, including a bound on the cost of estimation. The proofs do not guarantee improved log loss on new data.

## What did the controlled comparisons distinguish?

The entries below are **bits saved per 1,000 predictions** with adjusted intervals. Positive favors the change in the first column. Bold entries passed all directional criteria. The final row uses the matched subset only.

| Change | Electron | Creative Commons Open Source |
|---|---:|---:|
| Fixed blend → basic cues | +8.67 [−0.34, 18.18] | **+14.55 [5.51, 24.31]** |
| Fixed blend → entropy blend | +10.36 [−0.41, 21.73] | **+18.33 [8.23, 29.40]** |
| Basic cues → entropy blend | +1.68 [−2.47, 5.80] | **+3.78 [0.76, 6.80]** |
| Basic cues → quadratic blend | +1.06 [−1.17, 3.34] | **+2.34 [0.59, 3.95]** |
| Quadratic blend → entropy blend | +0.62 [−2.92, 4.13] | +1.44 [−1.29, 4.28] |
| Smoother → entropy blend | **+15.62 [1.92, 30.44]** | **+23.06 [9.48, 39.78]** |
| Fixed blend → alignment | +9.25 [−3.01, 21.91] | **+20.79 [10.19, 32.31]** |
| Alignment → entropy blend | +1.11 [−6.33, 8.84] | −2.47 [−8.54, 4.33] |
| Alignment → alignment with hidden state | −0.46 [−5.17, 4.61] | −1.26 [−4.34, 1.93] |
| Extra history cost in the trained reader | **+43.20 [6.26, 80.06]** | **+43.28 [11.71, 74.99]** |

### Why change the earlier text?

The last five bytes determine the count forecast once the prefix is long enough. To ask if earlier context matters, we kept the first byte, prefix length and final five bytes fixed and substituted a different middle from the Web training bank. On Electron 1,340 of 2,264 probes had a match. On Creative Commons 2,074 of 3,248 did. Each site retained every sampled publication day. We verified that rebuilding the original history left the predictions unchanged and that replacement preserved the count forecast exactly.

Changing text can also change how it splits into tokens. To measure that effect we ran a reader with the same tokenizer and unfinished-token treatment but only token frequencies. We subtracted its loss increase from the neural reader’s increase. On Electron the changes were 49.44 and 6.25 bits per 1,000 matched predictions. On Creative Commons they were 66.75 and 23.47. Unrounded subtraction gives the last row above.

This is evidence that the trained reader benefits from its original history on the matched subset. Donors can change topic, writing style or formatting. This intervention neither isolates a retrieved fact nor proves that the mixing rule uses earlier context. Adding the hidden state to the alignment rule did not yield a clear gain on either publisher.

## How the test was run

**Selection.** We fixed the protocol before collecting posts. We screened pinned snapshots of [Electron](https://github.com/electron/website/tree/4121cfe40235b12ae61caacfea510fc7f95f1b3c/blog) and [Creative Commons Open Source](https://github.com/creativecommons/ccos-website-source/tree/842d2dda68d1760b25db94af4f2c962e54320e87/content/blog/entries) through December 2024. We required at least 160 windows and 32 publication dates per site. We excluded ineligible formats, security topics, guest or external writing, translations, ambiguous attribution and duplicates. Of 115 and 125 files, 91 and 112 remained eligible. We kept up to four windows per post. The final sample contained 283 windows from 84 posts on 83 dates and 406 windows from 112 posts on 99 dates. The largest day contributed 2.47% and 1.97% of each sample. There were 35 and 36 distinct normalized author credits.

**Separation.** We checked publisher aliases and earlier collections, including 1,676 reconstructed posts and 4,177 previously selected blocks. We screened normalized titles, Git identities, 32-token spans and full 64-byte targets. A separate replay matched the selection and every byte before scoring. Unobserved mirrors, paraphrases and common foundations remain possible. Electron and a prior project, Node.js, share a foundation. This tests transfer across two sites, without an implied forecasting horizon.

**Task.** We sampled eight positions per 64-byte text window. With zero-based window index $i$ within each site, position $j$ from 0 to 7 uses offset $8j + ((i+3j)\bmod 8)$. The first input byte precedes the window and is unscored. At a probe, only this anchor and bytes before the offset are visible. All prefixes, including short ones and donor misses, contribute to the first nine rows. The history test requires a changed middle and at least 100 matches over 20 dates. Only that contrast drops unmatched prefixes.

**Training and controls.** Six previously trained dot readers at update 216 used the same tokenizer with leading-space joins and the [unfinished-token readout](../bytes/README.md). All fitting used older Web data. The trust rules used 15,496 predictions from 480 fitting hosts and 5,384 from 164 validation hosts. No tuning or tokenizer learning used these new sites.

* In the [score file](scores.csv), P is Witten–Bell byte prediction with up to five bytes of history, R is the token-frequency reader and M is the trained reader. S adjusts the sharpness of P and mixes it with R using visible cues. S itself can use distribution summaries. The added-feature tests apply only to the final neural correction.
* The basic rule sees ten features covering length and count support, both peak probabilities, agreement about the most likely byte and two unfinished-token weights. The likelihood gates add the two collision probabilities (self), the cross-overlap (cross), all three (both), squared distance alone (distance), or two Shannon entropies plus equal-weight Jensen–Shannon divergence (shape). The two sets of three features have matched dimension. All use a sigmoid weight and validation shrinkage toward the fixed blend.
* The alignment (align), squared regression (square) and likelihood (log) controls use a broader set of features including distance and concentration. B indicates these features alone and H adds a 48-dimensional reader state. The alignment comparison changes features and fitting objective together. It does not isolate the objective.

**Uncertainty.** Average paired differences over the six starts, resample complete publication days 30,000 times per publisher and divide each resampled total by its probe count. Percentile endpoints at 0.125% and 99.875% apply a Bonferroni correction to the 20 comparisons. The intervals condition on trained starts and donor selection. A directional pass requires an adjusted lower limit above zero, at least five favorable starts, positive effects after each single-day deletion and a mean saving of at least 0.5 bit per 1,000 probes, or 2 for history. Reverse the signs for harm. Joint support requires both publishers. We also report every single-author deletion range in [the contrasts](contrasts.csv). The two cross-site passes retained positive signs on every such deletion. Days can share authors. These intervals cannot quantify variation over all possible publishers.

**Audit.** A second implementation reconstructed all six runs and all 20 decisions. The largest observed-byte probability difference was under 1.32 × 10⁻¹⁴. All 562,224 top-choice hit flags and 33,072 donor assignments or misses matched. The public files contain aggregates. Run the checks below from this directory with Python 3 and a Lean 4.23.0 project with matching Mathlib.

```sh
python3 check.py
lake env bash proof.sh
```

The Python check recomputes decisions from the released tables. Repeating the full paired bootstrap would require individual predictions. The Lean check recompiles 38 statements with warnings treated as errors and audits their axiom dependencies.
