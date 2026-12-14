# Can extra training target just one decision?

A decoder has to predict both whether a token will repeat and which token comes next. A small extra output layer can improve the second decision on news while leaving every familiar probability intact. This worked for both dot and radial models. The extra layer transferred poorly to books and abstracts.

![Paired comparisons and source reversal](outcomes.png)

## 1. Change the loss

Call an ID new when it has yet to appear in the actual causal prefix. Ordinary training O pays the negative log probability of the next token. For a new target, A adds a quarter of the loss computed within the new set alone. W instead adds a quarter of the ordinary loss on those same targets. S scrambles the extra gradient among non-target coordinates while preserving its norm. Its severe clipping makes S a weak control.

The [population proof](proof.md) shows that the true positive distribution uniquely minimizes the expected A loss over unrestricted positive predictions. Yet shared parameters must serve many prefixes. Against O, A saved 2.31 and 2.90 millinats per target on Reuters for dot and radial, and 6.59 and 5.71 on BillSum. The familiar-target contributions worsened by 5.54, 5.13, 1.56 and 1.85 respectively. All four failed the one-millinat safety margin. No consistent advantage over W emerged.

[Scores](pilot-metrics.csv) · [Adjusted tests](pilot-tests.csv) · [Learning curves](pilot-history.csv)

## 2. Locate the early tradeoff

Start branches from identical weights and Adam state at steps 64, 192, 320 and 448. Compare the same next eight batches. Swap only the untied vocabulary projection including its bias in both directions between A and O. The body includes final normalization. Averaging the two swap orders splits the interaction equally. If T is total cost and D is body-only minus projection-only cost, the body gets (T + D)/2.

For Reuters dot, T = 1.169 and D = 1.126 millinats per target on familiar IDs, dividing by all targets. That puts 98.2% of the estimated early cost in the body. Radial gives 98.1%. BillSum showed no clear early cost. New-target gains passed in all four cells. A beat W on news and lost to W on bills. These are short branches averaged over checkpoints. They cannot identify one attention head or explain the entire trajectory.

[Swaps](step-scores.csv) · [Tests](step-tests.csv) · [Linear approximation by block](step-blocks.csv) · [Drift](step-drifts.csv) · [Frequency](step-frequency.csv)

## 3. Isolate the update

Train three rank-16 maps from 192 to 2,046 alongside the ordinary model. Each receives detached states and starts with zero output. C learns conditional loss on new targets only. O and W here denote matched extra maps trained with the ordinary or reweighted full loss. All three receive the same protection at evaluation. The raw variants omit protection.

For each prefix subtract the change in log-sum-exp over new IDs from every edited new score. The [finite-step proof and example](tangent.md) explain why this preserves every familiar probability and all proposed odds among new IDs. The largest observed familiar probability error was below 1.4 × 10⁻¹⁵ in double precision. A new ID can still overtake a familiar one in the ranking.

C saved 2.91 and 2.51 millinats per target on Reuters and 2.40 and 2.33 on BillSum against the base. It cleared both matched controls only on Reuters. Only dot W passed the separate two-source test for a control against base. Neither result supports broad adoption. The larger descriptive losses elsewhere restrict the claim to these development conditions.

[All scores](residual-scores.csv) · [Adjusted tests](residual-tests.csv) · [Training](residual-curves.csv) · [Scorecard](../../BENCHMARKS.md)

## Evidence boundaries

Each study used 16 paired starts per architecture. The ordinary ABAB schedule exposed each fit to 512 batches of 32 × 150 targets. Base training and optimizer states replayed exactly. Each source has 256 previously inspected windows of 150 targets. Wire means Reuters, bill means BillSum and articles means abstracts. Primary comparisons use Reuters and BillSum. Books and abstracts are descriptive. Perplexity exponentiates mean log loss. CSV losses are in nats.

The three studies used separate families of 16, 16 and 20 contrasts. Each uses 100,000 paired resamples of starts and document groups, percentile tails of 0.025 divided by family size, at least 13 consistent starts and agreement under every single group deletion. These adjustments cover the specified families on reused panels. Independent confirmation remains open. The studies took 1,522, 1,087 and 793 L4 seconds across 32 jobs each, including all arms. Equal training exposures allow extra computation for auxiliary losses and heads.
