# When a repeated symbol becomes too convincing

A memory reader sees a run of spaces. At first, predicting another space is sensible. After many repetitions it can become so confident that a single non-space costs more than it gained on the whole run. We tested an update that reduces this overconfidence.

**The correction helped on three additional documentation samples. The overall transfer test failed.** The PubMed interval still allows more harm than the specified tolerance. This experiment uses a small count-based reader with learned corpus statistics. It does not establish better neural pretraining.

![Contributions of repetitions and exits](exit-cost.png)

## Worked example

For a two-way choice let m be the logit of another space minus the logit of leaving the run. If the run ends, the loss is log(1 + exp(m)). If it continues, the loss is log(1 + exp(−m)). Subtracting the second from the first gives exactly m. At m = 8, a correct continuation costs about 0.00034 nats. A wrong continuation costs about 8.00034.

Let r count earlier instances of the current symbol immediately followed by itself, excluding slots without a predecessor. For r ≥ 1, if those instances contribute an average score a and other slots contribute b, the updated correction is

    (r a + b) / r = a + b / r.

This stops identical contributions from growing linearly and also shrinks the other evidence. The base log probability is unchanged before conditional normalization. [Four Lean proofs](Repetition.lean) · [Axiom audit](proof.log). The bound in the proof assumes an upper bound on a and a nonnegative b. The binary identity describes a simplified choice.

## The frozen comparison

For each current token A, collect earlier occurrences with a visible predecessor and successor. The base WB1 forecast mixes their continuation counts with the training unigram using the number of distinct continuations as prior strength. The unigram has a half count per symbol. Only redistribute probability within the set of observed continuations, leaving the set's total mass unchanged. If fewer than two distinct continuations exist, the forecast stays fixed.

Token vectors contain positive pointwise mutual information with left and right neighbors, normalized to unit length when nonzero. All were estimated from the same 16,384 Web training windows as in the [pair-score study](../cycles/README.md). Each earlier occurrence contributes a weight times the cosine similarity between its successor and each candidate. The weight is 2.28016893 for an exact predecessor match. Otherwise it is 1.03410317 times the cosine similarity between predecessors. These coefficients were fitted once on 1,024 Web training windows.

The uncapped reader adds the summed correction to the log of WB1. The self-transition cap divides the correction by max(1,r). Both normalize over the observed continuations. The rule uses only the prefix and applies to every token ID. A sensitivity check divides only the self-transition terms. It can perform better on articles, so the full divisor is not uniquely justified.

|Additional panel|Groups|Targets|WB1 PPL|Uncapped PPL|Capped PPL|Savings vs uncapped, millinats per target|
|---|---:|---:|---:|---:|---:|---:|
|C4|384|98,304|103.36|101.79|101.60|1.95 [−0.10, 9.75]|
|FineWeb-Edu|384|98,304|106.47|104.57|104.58|−0.03 [−0.09, 0.03]|
|PubMed|384|98,304|84.33|81.94|81.97|−0.36 [−1.68, 0.77]|
|arXiv|384|98,304|74.48|72.56|72.53|0.33 [−0.57, 1.31]|
|SciPy|301|63,360|54.90|59.30|50.92|152.24 [117.72, 190.54]|
|scikit-learn|207|44,928|62.26|64.10|57.59|107.03 [73.77, 146.32]|
|pandas|177|53,056|49.17|56.37|45.44|215.58 [168.49, 267.61]|

Each 129-token window contributes the last 64 targets over 2,046 possible symbols. Means include missing candidates. Groups are Web hosts, scientific documents or Python files. All article sources were previously studied in the archive. The documentation samples use the first 129 symbols of individual unstripped docstrings, up to 12 per file. Other research has used some of these same packages. We screened previous host hashes and exact 32-token overlaps with the training and earlier evaluation windows in this sequence. This cannot exclude shorter or paraphrased overlaps. Article samples and software documentation differ in formatting, subject and window construction.

The locked test required savings against uncapped above 10 millinats on each documentation panel with positive adjusted lower bounds, lower bounds above −1 on each article panel, and positive lower bounds against WB1 everywhere. Paired intervals use 30,000 resamples of whole groups with Bonferroni adjustment over 14 contrasts. Only PubMed missed. [All scores and secondary controls](capscores.csv) · [Contributions](capslices.csv). In capscores.csv, nll and ppl describe the named row. Gain is that row's NLL minus the self-capped NLL in millinats. The hit column counts positions with at least two candidates including the target.

## What drove the effect?

In pandas the update saved 254.93 millinats per total target when a different symbol followed and cost 39.35 when the same symbol followed. These sum to the 215.58 gain. The subset with space as the current symbol contributed 207.44. The categories use the actual next symbol only for analysis. The savings mostly concern repeated formatting. We do not have evidence here for better semantic understanding.

## How we found it

1. Frozen partial matching beat exact-only cosine, exact counts and an equalized partial-weight control on the first 768-group panels of C4, FineWeb-Edu, PubMed and arXiv. Savings over exact-only were 0.62, 0.51, 2.13 and 1.13 millinats per total target. Every primary mean exceeded 0.5 and all adjusted lower bounds exceeded zero. These were opened panels. APNIC and DataCite were descriptive. On Matplotlib, Pillow and PyQtGraph docstrings, the same partial matching cost 37.54 to 42.09 millinats versus exact-only. [Scores](scores.csv) · [Tests](tests.csv). Split denotes the uncapped model. Positive savings favor split.
2. The loss reversal was concentrated after spaces. Removing past space-to-space contributions improved the uncapped reader but lost to deleting the same number of uniformly random slots on three additional samples by 36.10, 78.15 and 34.80 millinats on Tornado, Bokeh and NetworkX. That intervention failed. The 32 random draws per prefix approximate expected loss. [Interventions](edits.csv).
3. Scaling all evidence by the largest continuation count helped documentation but reduced gains on ordinary text. This motivated the narrower self-transition rule. [Exploratory scaling](scaling.csv). The final seven panels above were kept out of this choice.

An independent sequential implementation checked every final position across all eight forecasts. [Numerical audit](replay.log). [Plot source](picture.py).

## Try the reader

The [NumPy reference](reader.py) implements all three principal forecasts. Call `prior, similarity = corpus_statistics(training)` with a two-dimensional array of training windows, then `forecast(prefix, prior, similarity, mode="self")` with a one-dimensional prefix and zero-based IDs. Modes `wb1` and `split` produce the count baseline and uncapped variant. The supplied coefficients are fixed to this study. The [sample replay](reference.log) reports panel, number of checked positions and maximum absolute discrepancy in log loss. No raw text or token windows are distributed.
