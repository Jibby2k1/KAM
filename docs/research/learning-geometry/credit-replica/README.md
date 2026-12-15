# What should a model keep when it specializes?

Training on news or legislative summaries can change which words a model expects almost everywhere. We measured that shift on training text and subtracted it once. The model kept its learned distinctions between contexts.

**The correction beat ordinary adaptation in all eight comparisons on two new collections.** This was a small improvement of about 0.25–0.85% in perplexity. A single confidence adjustment to the original model performed better on Swift. We found no clear advantage specific to the spline.

![Paired changes in loss from adjusting the output bias](replication.png)

Dots average the two disjoint adaptation halves. Small ticks show each half. Bars are simultaneous intervals. Positive means the corrected model predicted better. The right panel asks a harder question. Would we have been better off skipping adaptation?

## What transferred?

Loss saved over ordinary adaptation, in millinats per target with 95% family intervals.

|Training → new prose|Staged spline|Additive|
|---|---:|---:|
|Reuters → Swift|5.93 [3.91, 7.60]|5.90 [3.78, 7.55]|
|Reuters → Julia|2.53 [0.29, 5.66]|2.50 [0.33, 5.63]|
|BillSum → Swift|8.31 [5.44, 11.48]|8.17 [5.36, 11.16]|
|BillSum → Julia|8.54 [4.78, 12.74]|8.41 [4.94, 12.45]|

- **Partial repair passed.** Every lower bound exceeded zero and both training halves improved in each comparison. On the original domains the corrected heads kept about 87% of the Reuters gains and 80% of the BillSum gains. Both passed the planned 75% retention threshold. There was a cost at home. For instance, Reuters spline perplexity went from 36.27 initially to 35.51 after ordinary adaptation and 35.61 after correction.
- **The stronger test failed.** Subtracting the full shift beat just resetting the learned bias in all eight comparisons. Against skipping adaptation, only Reuters → Julia clearly improved for both heads. Scaling the initial scores beat correction on Swift for both training sources and both heads. This scale used the fitted update to estimate one number.
- **Spline specificity failed.** All corrected spline vs corrected additive intervals included zero. These results concern a short predictor combined with a frozen decoder. They cannot establish a general pretraining improvement.

Swift contributes 128 proposals in 69 groups, Julia 56 blog posts in 35 groups. One Julia byline is collective. The new texts were screened before scoring against 453,699 historical reference entries, including repeats. All windows were reconstructed from the pinned project files. We verified the fitted adjustments in reversed window order and independently replayed four windows per evaluation run in log space. The local design and decision rules were fixed before scoring. This was a private registration, without external timestamp verification.

[Try the two-token example](https://www.raulv.dev/KAM/results.html#credit-replica) · [Plot code](figure.py)

## What exactly changes?

For each possible next token, compare its score before and after adaptation on the same source contexts. Subtract the mean difference from its final bias. Centering scores across the vocabulary first changes the result by a common constant, which cancels in softmax.

For example, suppose a token's score rises by 3 after one prefix and by 1 after another. With equal weights the adjustment subtracts 2 everywhere. The changes become +1 and −1. A preference shared by both contexts disappeared, but the difference between their responses stayed at 2.

If a token's score is h(x) + b, resetting only b removes the bias update. The full correction additionally subtracts the change in the average of h(x). It preserves how the score difference between two tokens varies from context to context. It can still change token rankings within a context. It does not restore the old average probabilities. The [four Lean identities](Bias.lean) cover the algebra before softmax, [checked with standard axioms](Bias.log). No speed claim follows from these tests.

## Evaluation design

Both short predictors use the last two tokens, 32 coordinates and 2,046 possible next pieces. Start from the same pretrained additive model. One arm continues additive learning. For the staged arm, absorb its existing linear scales into the input tables and add a centered absolute-difference term initially weighted zero. Then update all parameters. Both arms take 64 AdamW steps on 256 source windows, four per step. They start with the same mathematical predictions.

For each of Reuters and BillSum, split the previously used adaptation set into disjoint halves. Repeat on both halves and three paired starts. This gives 24 fits, conditional on the original pretraining and the two halves. No new training corpus. Compute all adjustments on the corresponding training half only. The scale reference multiplies the original scores by a single positive factor obtained by projecting the remaining update after mean subtraction onto the original scores, weighted by the original short predictor's probability covariance.

Each prediction averages the short model's probability with one frozen decoder's probability. Average the log losses across two such decoder partners. Score 149 targets per window. Perplexity is the exponential of mean negative log likelihood. First-choice accuracy is a fraction. Each evaluation document contributes one window. The two training sources use the same outside texts.

The [score table](scores.csv) gives each arm. [Contrasts](tests.csv) are in millinats per target. C denotes staged and D additive. Positive favors the correction against the named comparison. Gain is ordinary adaptation over the starting model, retain is corrected gain less 75% of ordinary gain and CvD compares the corrected heads. Uncertainty uses 50,000 paired bootstrap draws over starts and document groups, keeping the two fixed training halves together. The 95% family intervals adjust for 46 tests. Three starts limit the estimate of seed variability.

## Text sources

The new panels use [Swift Evolution proposals](https://github.com/swiftlang/swift-evolution/tree/e5727a8a8f0c8c690f455627afe2cbae13cb0a8f/proposals) and [Julia blog posts](https://github.com/JuliaLang/www.julialang.org/tree/05ef048d90e798ddc90584aee0eb9a6c529a27cd/blog). These measure prose prediction, not programming ability. Use bylined English prose prefixes after markup removal and exclusion of code blocks. Group by linked author names or lexical overlap. Historical screens cover known authors, titles, token spans and text similarity. Missing aliases, reused ideas and shared sources can remain. In-source checks reuse opened panels of 256 windows each from [Reuters-21578](https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html) and [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f). Only aggregate results are released.
