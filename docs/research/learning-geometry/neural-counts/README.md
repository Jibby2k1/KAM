# The first match did most of the work

A small decoder can use a simple memory. Look back for the last two symbols together, count what came next, then raise the score of each observed continuation. Giving diminishing credit to repeats improved predictions on all seven previously examined text panels in the aggregate comparison by text type. A learned gate failed to beat the logarithmic rule in either text type.

![Gate gradients after spaces during training and perplexity comparison](neural-counts.png)

## How to read the experiment

Suppose the current pair occurred three times before, followed by A, A and B. A gets count two and B gets one. With amplitude one, the logarithmic rule adds 1.585 to A's logit and 1 to B's. Unseen candidates gain zero. All 2,046 candidates compete in the same softmax. Only continuations already visible at prediction time count.

| Readout | Articles PPL | Software docs PPL |
|---|---:|---:|
| D · plain dot |104.18|75.60|
| S · count |95.28|64.93|
| F · count divided by self-transition frequency, floored denominator of one |94.91|66.53|
| L · log₂(1 + count) |94.83|60.47|
| G · power conditioned on this passage |95.46|62.14|
| P · power conditioned on another passage |95.52|62.23|
| H · separate first and later weights, this passage |94.57|61.38|
| K · separate weights, logarithm |94.82|60.51|
| Q · separate weights, another passage |94.58|61.31|

Lower perplexity is better. We exponentiate the mean loss across starts and equally weighted panels within each column. The last three rows are a follow-up on the same samples.

**Where did the improvement come from?** In a [post hoc swap](swap.csv), adding L's fitted rule and scale to D without updating D saved 86.36 of the 93.96 millinats per article target gained by training with L. On docs it saved 184.36 of 223.25. That recovers about 92% and 83% respectively. The scale came from a trained memory model. This does not show how well an independently calibrated frozen decoder would do.

## What the gate could learn

For positive count c the gated bonus is a c^(1−g), where g is a sigmoid of an affine function of the normalized hidden state. Its derivative with respect to g is −bonus × ln(c). At c = 1 that derivative is exactly zero. At c = 0 we assign a constant zero. Unless some candidate occurs twice, this gate gets no direct learning signal from that prediction.

Across 12 sampled batches per start only 9.4–10.7% of positions had a repeated candidate. At the final checkpoint, 85.7–96.0% of the summed absolute local loss derivative with respect to the gate preactivation came after a space. This measures local sensitivity, not the fraction of parameter updates. Replacing G's state input with unrelated training states at evaluation cost 0.17 millinats per article target and 18.62 on docs. Collapsing whitespace runs reduced the docs cost to 0.18. This changes positions and context. On the 36,802 retained docs targets, PPL was 134.98 for D, 113.92 for L and 115.70 for G. Compare within that slice only.

**Separate the first match from later ones.** Let x be the transformed count, either the power or logarithm. The continuous linear spline a x + (b−a) max(0,x−1) pays a for the first unit and b for each additional unit. For example a = 0.87 and b = 0.49 gives 0, 0.87 and 1.36 at x = 0, 1 and 2. A straight line through the first two gives 1.74 at two. [Lean](Hinge.lean) verifies the exact interpolation and affine obstruction for arbitrary real coefficients. The trained scales are positive and the inputs are transformed counts. This example concerns the transformed axis. [The gradient proof](Evidence.lean) is separate. Both were checked with Lean and Mathlib 4.23.0, warnings as errors, with [standard axioms](hinge.log) [only](proof.log).

H saved 9.34 [8.40, 10.34] and 12.33 [9.53, 14.28] millinats per target over G. Positions with maximum candidate count one contributed 8.86 and 12.08 per total target respectively. Several distinct candidates can each have one occurrence. The improvement concentrated where the exponent cannot change the bonus. Joint retraining also changes the decoder, so this decomposition cannot isolate a single causal parameter.

## Controls and decisions

G beat D by 87.36 [81.13, 94.90] and 196.00 [185.37, 207.41] millinats per target. But L beat G by 6.59 [0.29, 12.87] and 27.26 [17.62, 35.48]. H versus K saved 2.58 [−3.34, 7.90] and −14.28 [−23.91, −4.32]. Neither G versus P nor H versus Q established an advantage. P and Q were trained with circularly shifted batch rows and evaluated with independent training donors. That lets the model adapt to unrelated inputs, unlike changing a trained gate only at evaluation.

Both gates failed their decision rules. Each needed at least two millinats saved against each designated control in both columns, positive means for every paired start and positive adjusted lower bounds, plus gains on collapsed docs against D and L for G, or G and K for H. See [primary](decisions.csv) and [follow-up](split-tests.csv). Intervals use 20,000 paired group and start bootstrap draws with Bonferroni correction across ten and eight raw contrasts respectively at family level 95%. Three starts give limited information about retraining variability.

## Scope and audit

We trained a two-layer, three-head, width-48 dot decoder (261,246 parameters before memory) with paired starts 9430–9432 and identical batches. AdamW ran 144 steps × 8 windows × 128 targets, half Web and half software documentation. Data and updates match. Compute differs. A positive amplitude starts at 0.5, both split scales start there too, and the gate starts at 0.5.

Each fit scored the last 64 targets of one window per group. C4, FineWeb-Edu, PubMed and arXiv contributed 384 hosts or papers each. SciPy, scikit-learn and pandas contributed 301, 207 and 177 files. Total 142,144 targets per fit. No exact 32-token training overlap was detected. Related files could still share content. These opened panels support a mechanism study only.

[Reference readout](readout.py) · [Logit check](reference.log) · [Independent replay](audit.log) · [Follow-up replay](split-audit.log) · [Plot script](plot.py) · [Panel scores](scores.csv) · [Follow-up scores](split-scores.csv) · [Count contributions](split-frequency.csv) · [Training](trajectory.csv) · [Split scales](split-trajectory.csv) · [Gate probes](probes.csv) · [Amplitude swaps](amplitude.csv)

This release provides aggregate results and a reference implementation. It excludes training text, per-example records and checkpoints.
