# Can a prefix predict when hidden states will help?

The learned predictor gave the centered expert about 92% starting trust on both ACL Anthology abstracts and Wikipedia excerpts. Yet rare targets occurred in 0.37% of abstract positions and 1.67% of Wikipedia positions. On abstracts, simply carrying forward the first 32 tokens’ evidence beat the learned predictor in all nine starts for both architectures. On Wikipedia all five comparisons were inconclusive. Neither architecture passed the transfer rule.

![Distribution of the contribution to starting trust from the hidden state](distribution.png)

## Where the predictor went wrong

The plot isolates one number per document, the contribution of the decoder’s hidden state to the starting log odds. Among the five development sources in teal, Reuters and XSum occupy visibly different regions. The two new panels in orange occupy nearly the same region. The same vote had different consequences.

For dot on the abstracts, the learned starting weight H saved 2.176 bits on rare targets per 1,000 scored bytes relative to the odds predictor A. The cost on common targets was 2.846 bits. That left a loss of 0.670 bits overall. On Wikipedia the corresponding saving was 7.517 bits and the cost was 2.570, leaving a gain of 4.947. Even among prefixes with no rare token, H lost 0.837 on abstracts and saved 4.596 on Wikipedia. These comparisons with A describe the accounting. They do not isolate the value of learning the starting weight.

![Five paired comparisons and changes in trust after the suffix](prefix.png)

H beat the fitted constant, count and count-plus-evidence controls on abstracts. The best evidence against a document-specific mechanism comes from two other controls. Training with hidden summaries shuffled within sources produced statistically unresolved differences from H. Carrying forward the observed prefix evidence without fitting beat H by 1.050 bits per 1,000 bytes for dot and 0.914 for radial. The simple rule started at about 48% trust on abstracts. The fitted constant started near 97%.

Both architectures won three of ten required comparisons, lost one and left six unresolved. Using Wikipedia acquisition ranges for resampling also left the Wikipedia comparisons unresolved. This experiment tests a learned readout of frozen models. It cannot establish a difference in pretraining quality between dot and radial architectures.

## Is the readout recognizing the source?

On development data, even the model trained with hidden states shuffled within each source nearly caught H. We therefore ran an exploratory intervention on the already used validation documents. Write the starting log odds as the contribution of the intercept, count and prefix evidence, plus one scalar from the hidden state. Keep the first contribution and both experts fixed. Swap only that scalar between documents.

| Validation intervention | Dot | Radial |
|---|---:|---:|
| Original H | 7.040 | 6.892 |
| Shuffle within each source | 7.013 | 6.858 |
| Shuffle across the pooled set | 6.163 | 5.952 |
| Give every document its source’s mean scalar | 7.061 | 6.927 |
| Remove each source mean and restore the pooled mean | 6.694 | 6.491 |
| Count and evidence model E | 6.837 | 6.684 |

Values are bits saved per 1,000 bytes against A. We averaged 256 permutations without self-matches for each shuffle, then averaged over nine fits. The pooled shuffle can match two documents from the same source. The mean intervention uses knowledge of the source and other documents, so it is a diagnostic only.

Between-source variation accounted for 75.1% of the variance in the hidden contribution for dot and 70.4% for radial. Keeping just each source’s mean preserved the entire observed advantage over E. This implicates differences shared by many documents, such as style or token frequencies. It does not identify which feature drives those differences. [Intervention](probe.py) · [Measurements](probe.csv).

## Which information was available?

Start with [two frozen predictors](../posterior-trust/README.md). A adjusts the decoder’s odds for a rare token. C also uses the difference between the hidden state’s current advice and its earlier average. Both leave relative probabilities within each group unchanged. They share a 2,046-token vocabulary. The rare group contains 208 tokens seen fewer than ten times among 4,915,200 training targets.

Read 32 tokens. This gives 32 hidden states and 31 observed predictions. Set an initial probability of using C. Then score 119 next tokens, updating trust only after observing each actual outcome. The hidden-state model learns a starting weight while the decoder and both experts remain frozen. Changing the entire suffix in a test batch must leave every prefix feature unchanged.

| Arm | Starting information |
|---|---|
| K | One optimized probability shared by all sequences |
| N | Log of one plus the rare-token count in the prefix |
| E | N plus the cumulative prefix log likelihood ratio of C to A |
| H | E plus the average of 192 final hidden coordinates over the prefix |
| S | Same size as H, trained with hidden averages rotated by one document within each source |
| B | Equal trust before the prefix, then carry forward its observed likelihood ratio without fitting |
| U | Equal trust when the suffix starts |
| F | Fixed equal blend throughout, without updating |

A and C alone serve as controls. The hindsight reference takes the better expert for each realized suffix. For K, N, E, H, S, B and U, a suffix with log likelihood ratio G and starting log odds z saves exactly $\log(1+e^{z+G})-\log(1+e^z)$ nats over A. We verify the token-by-token calculation against this identity. [Worked derivation and proof](geometry.md).

## What was held out?

We reused five previously examined panels for development only. The first three quarters of each of Reuters, reviews, XSum, arXiv and C4 gave 4,992 fitting windows. The remaining 1,664 chose a penalty or a constant fallback for each predictor. All were outside the decoder and readout fitting sets. Training-only standardization and clipped features were shared across models within each fit. Two initializations reduce optimization sensitivity. The feature-dependent objective can have local optima.

The test sets were locked before evaluation, with no screening on model performance or rare-token counts. We froze selected parameters before starting evaluation jobs. The [2025 ACL and EMNLP abstracts](https://github.com/acl-org/acl-anthology/tree/210a43ee64016b45011ce2e965c1751ca7b20ed1/data/xml) provide 1,024 centered windows with no shared normalized author names. The [English Wikipedia sample](https://huggingface.co/datasets/wikimedia/wikipedia) provides 512 distinct article families from the November 2023 snapshot. Of these, 341 use the center, 163 the start and eight the end of the archived text. These are new windows for this test. Earlier work used both source families and the underlying Wikipedia articles. Exact 32-token exclusion checks cannot rule out similar subject matter or paraphrases.

We paired nine initializations across predictors and kept the two architectures separate. Each of 180,000 draws resamples starts and 32-window blocks with replacement. Divide the total paired loss difference by total scored bytes within the draw. Two-sided percentile intervals adjust for all 20 comparisons with Bonferroni correction. A win needs a positive lower bound and at least eight favorable starts. A loss reverses both signs. Advancement requires H to win all five comparisons on both sources for a given architecture.

[Protocol](PLAN.md) · [Scores and subsets](scores.csv) · [Intervals](tests.csv) · [Wikipedia acquisition group sensitivity](acquisition.csv) · [Replay checks](audit.log) · [Statistical audit](verify.log). Replays require private source windows and earlier run artifacts.

## Next-token perplexity

Lower is better. Counts are actual rare suffix targets out of all scored targets.

| Panel | Decoder | Rare / targets | A | C | F | U | B | K | N | E | S | H | Hindsight |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ACL | dot | 456 / 121856 | 175.660 | 176.029 | 175.598 | 175.524 | 175.517 | 175.971 | 175.972 | 175.968 | 175.890 | 175.911 | 175.023 |
| ACL | radial | 456 / 121856 | 174.114 | 174.390 | 174.021 | 173.959 | 173.953 | 174.342 | 174.343 | 174.341 | 174.265 | 174.293 | 173.488 |
| Wikipedia | dot | 1017 / 60928 | 163.090 | 161.661 | 161.543 | 161.593 | 161.631 | 161.576 | 161.576 | 161.568 | 161.584 | 161.578 | 161.023 |
| Wikipedia | radial | 1017 / 60928 | 161.128 | 159.642 | 159.570 | 159.605 | 159.634 | 159.560 | 159.559 | 159.552 | 159.563 | 159.580 | 159.050 |

## Does the hidden summary add value?

Bits saved per 1,000 scored bytes. Positive favors H. Brackets give adjusted intervals.

| Source | Decoder | Control | Saving | Favorable starts |
|---|---|---|---:|---:|
| ACL | dot | K | 0.1606 [0.0561, 0.3035] | 9 / 9 |
| ACL | dot | N | 0.1626 [0.0611, 0.2970] | 9 / 9 |
| ACL | dot | E | 0.1525 [0.0558, 0.2829] | 9 / 9 |
| ACL | dot | S | -0.0561 [-0.1462, 0.0360] | 3 / 9 |
| ACL | dot | B | -1.0503 [-1.2199, -0.8739] | 0 / 9 |
| Wikipedia | dot | K | -0.0046 [-0.1156, 0.0880] | 4 / 9 |
| Wikipedia | dot | N | -0.0059 [-0.1248, 0.0899] | 4 / 9 |
| Wikipedia | dot | E | -0.0313 [-0.1792, 0.0684] | 4 / 9 |
| Wikipedia | dot | S | 0.0225 [-0.0650, 0.1514] | 5 / 9 |
| Wikipedia | dot | B | 0.1758 [-0.2895, 0.6453] | 9 / 9 |
| ACL | radial | K | 0.1327 [0.0408, 0.2432] | 9 / 9 |
| ACL | radial | N | 0.1360 [0.0494, 0.2426] | 9 / 9 |
| ACL | radial | E | 0.1299 [0.0447, 0.2362] | 9 / 9 |
| ACL | radial | S | -0.0728 [-0.1549, 0.0067] | 2 / 9 |
| ACL | radial | B | -0.9143 [-1.1396, -0.6489] | 0 / 9 |
| Wikipedia | radial | K | -0.0683 [-0.2485, 0.0464] | 3 / 9 |
| Wikipedia | radial | N | -0.0709 [-0.2645, 0.0481] | 4 / 9 |
| Wikipedia | radial | E | -0.0935 [-0.3119, 0.0370] | 2 / 9 |
| Wikipedia | radial | S | -0.0569 [-0.1706, 0.0267] | 2 / 9 |
| Wikipedia | radial | B | 0.1795 [-0.2908, 0.6479] | 8 / 9 |
