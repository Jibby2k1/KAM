# A good forecast can be a poor training target

A neural decoder and a frequency table can help each other at prediction time. Should they share the loss during training? In a small controlled experiment, the answer depended on where we tested. Training through their mixture worked best on held windows from the training corpus. Training the neural component directly gave better average hybrid forecasts on three technical text collections.

**None of the registered training or architecture comparisons passed the full decision rule.** Direct supervision gave small gains in an exploratory comparison. The spline learned a measurable bend with no reliable predictive advantage over a matched affine query.

![Loss during learning and held savings](specialist.png)

## One decision inside a language model

Consider a piece of text like “The object stores a …”. We ask which new token might come next. “New” means absent from the current prefix. Eligible IDs decode to at least two ASCII letters after stripping whitespace and can be fragments. A causal order-two Witten–Bell count model sets the mass for unseen tokens, distributed using a source unigram prior. We replace only the proportions inside the eligible unseen group. All other outputs stay fixed. An equal blend of the neural component and the bigram table makes this conditional forecast.

The table uses 96 separate windows of scikit-learn, PyTorch and Unix manuals, with a unigram pseudocount of 0.5 per ID and a bigram smoothing strength of 53.1081 selected previously on different documentation. In the [inference study](trust.md) we also asked whether entropy could improve on equal weights. Its three evaluation panels became opened diagnostics for this training study.

## Where does the learning signal go?

Let q be the neural probability of the correct token inside the group, g the table probability, and x = −log q. The extra mixture loss is

    L(x) = −log((exp(−x) + g) / 2)
    L′(x) = q / (q + g) = r
    L″(x) = −r(1 − r).

If q = .01 and g = .09, only 10% of the direct conditional gradient survives in the extra term. Swap the two probabilities and 90% survives, despite the same mixture forecast. This factor equals the posterior probability that the neural component generated the answer under an equal mixture. It needs the training label. The gate used during inference cannot see it.

[Five Lean theorems](Responsibility.lean) establish the derivatives, bounds, half-weight threshold and chain rule for fixed positive g. [Axiom audit](responsibility.log). Concavity here concerns scalar loss x. It implies no general curvature or convergence guarantee in network parameters.

## The paired test

All runs train from scratch on 96 updates of eight 150-target windows, 115,200 predictions per fit. Each seed uses a different random permutation and every arm within it has the same batches, initial outputs, AdamW schedule and clipping. Three starts and seven arms give 21 fits. This matches data and updates. Additional objectives have extra computational cost.

- **D** is ordinary dot attention, 635,742 parameters.
- **A** adds a trainable affine query transformation mixing neighboring coordinates. **S** uses trainable hinge coefficients with fixed knots at −0.75, 0 and 0.75. Both have 636,702 parameters. Dot products score the transformed queries.
- **0** trains ordinary next-token loss. **1** adds the conditional neural loss. **2** adds the conditional mixture loss. Extra terms apply only on eligible new targets and are summed over those targets then divided by the full target count. D is a reference under objective 0 only.

The test includes 128 distinct held windows from the training bank per seed and 59,100 external targets. No 32-token window matched between the external panels and the sampled training stream or the table source. This does not exclude shorter overlaps.

|Affine training objective|Held bank PPL|Bokeh PPL|scikit-image PPL|Vim help PPL|
|---|---:|---:|---:|---:|
|Ordinary|296.3|131.6|142.6|241.9|
|Direct conditional|290.8|131.3|142.3|241.2|
|Mixture|288.3|131.5|142.5|241.5|

These are full-token perplexities of the hybrid. The bank varies by seed. In the bank, the ordinary standalone neural decoder scored about 186 PPL and already beat this hybrid. Compare objectives within the same column and predictor.

On external sources, mixture training raised standalone affine decoder loss by 32.6–39.8 millinats per token relative to ordinary training. Its hybrid saved only 0.65–1.88. Direct supervision saved 1.95–2.89 in the hybrid while raising standalone loss by 5.38–7.70. All spline vs matched affine hybrid differences were below 0.016 millinats in magnitude and every corresponding interval spanned zero.

[Full scores](results.csv) · [Contrasts](contrasts.csv) · [Training summaries](train.csv) · [Progress](progress.csv) · [Exploratory direct vs ordinary](conditional.csv). Primary contrasts are objective 2 vs 0 and 1 for each matched arm and S vs A at each objective. Passing required a saving above two millinats, positive means for all starts, a positive adjusted lower bound and standalone cost below ten millinats on each external panel. Intervals resample paired starts and groups (16 Bokeh and 19 scikit-image subpackages, 47 Vim filename prefixes), 50,000 draws with 21-way Bonferroni adjustment. The six direct-vs-ordinary contrasts form a separate exploratory family. Only three starts and imperfect file grouping limit inference.

## How much did the spline change?

![Departure from affine behavior](bends.png)

Fit a straight line to each coordinate’s hinge adjustment on the first 16 training windows. Compare the intact and linearized maps on 12 windows per external project. Hold each block's incoming states fixed. At step 96, the squared residual relative to the squared hinge adjustment averaged 3.8% across layers, objectives and starts. The remainder changed the highest-scoring key on about 1.06% of head–position pairs. These fractions describe different quantities. They do not measure a percentage of model performance. [Geometry](geometry.csv). Deleting entire hinges is a different intervention, labeled cut in the scores.

## Does table coverage explain the reversal?

On held training-bank windows, the preceding-token/answer pair was present in the table on 14.6% of eligible new decisions. On external panels this rate ranged from 24.9% to 35.8%. The ordinary model's mean neural responsibility was only .062–.069 on covered external cases, versus .566–.599 on uncovered ones.

Reweighting each external panel to the bank's covered fraction still left mixture training behind direct training by 2.16–4.81 millinats per affected decision. On the bank, the mixture advantage was concentrated in uncovered pairs. That advantage did not survive on uncovered external pairs. This diagnostic uses the true answer and is unavailable before prediction. [Coverage breakdown](support.csv) · [Reweighting](reweight.csv). The training loss changes which mistakes receive feedback. The scope of this experiment leaves the cause of transfer failure open.

In support.csv, mixGain is the reduction in loss versus direct supervision in nats per affected decision within the stratum. Contribution is in millinats per total token. In reweight.csv the final three columns are in millinats per affected decision.
