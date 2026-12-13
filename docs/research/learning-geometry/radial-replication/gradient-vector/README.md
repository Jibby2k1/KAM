# Does the first layer benefit from the size or direction of the correction?

In the first layer, neither gradient direction nor length consistently improved prediction across text, speech and textbooks. Reversing the component along the key changed how the model learned. The two candidate gradients grew less aligned. Only one of 42 comparisons cleared the adjusted test, a rank advantage on text for the original gradient over reflection. The corresponding loss advantage remained uncertain.

## An unexpected change in the geometry

![Local gradient measurements over training](path.png)

Call the incoming key gradient without the direct penalty derivative x, and the full gradient y. In the first 32 updates their average cosine was about 0.72. Over the final 512 updates it stayed at 0.723 under ordinary full differentiation and fell to 0.411 under reflection. This compares x and y computed at each model’s own weights. It does not compare the weights of two models.

The full model’s average fraction of squared gradient length along the key rose from 5.04% for x to 30.91% for y in that last interval. The correction alters the geometry substantially. Its benefit to prediction depends on what happens downstream.

In an exploratory check, the measured norm of y was zero 162,939 times under reflection versus once in the full model, out of 265,420,800 key observations per condition. All nine reflected runs contributed, ranging from 54 to 56,358. This affected 0.0614% of observations. Zero norms alone cannot explain the cosine gap since each observation changes the mean by at most twice its weight. Finite precision may turn small measurements into zeros. We did not measure saturation directly. [Counts by start](zeros.csv)

## Prediction at update 2048

| Calibrated perplexity ↓ | Full | Direction | Length | Reflection | Omission |
|---|---:|---:|---:|---:|---:|
| Text |163.23|163.07|163.54|164.79|163.77|
| Municipal transcripts |166.85|167.50|167.48|164.94|166.58|
| Textbooks |176.52|176.76|176.65|177.27|176.42|

![Training curves](learning.png)

Direction versus length saved 2.89 millinats per target on text [−3.30, 11.57], −0.14 on speech [−12.75, 12.95] and −0.64 on books [−7.70, 8.57]. On text the full gradient reduced mean log rank by 0.00722 [0.00017, 0.01467] versus reflection, with eight favorable starts. Its loss saving was 9.48 millinats [−1.60, 21.18]. Neither priority claim passed. Unresolved contrasts leave room for effects in either direction.

![Adjusted paired comparisons](endpoints.png)

## What the interventions mean

A key receives many weighted messages from queries. Call their sum **x**. The key penalty adds a vector parallel to the key, producing **y**. Choose the length and direction separately for each key in each head of the first block. The second block always uses the original derivative. All arms keep the same forward calculation.

| Code | Direction | Length |
|---|---|---|
| I · full | y | y |
| B · omission | x | x |
| D · direction | y | x |
| M · length | x | y |
| R · reflection | y with its component along the key reversed | y |

Reflection preserves the perpendicular component. Swapping lengths can change that component. The [Lean derivation](../key-gradient/proof/README.md) explains why. These are local controls before shared projection, clipping and AdamW. They do not fix the length of a parameter update. [Try the interactive example](https://www.raulv.dev/KAM/key-turn.html).

## Scope and checks

The first layer was chosen before reading the full [layer comparison](../key-gradient/README.md). It tests what the first layer adds when the second already receives the derivative. A different question is how the second layer learns. All three panels were previously evaluated.

The 192-wide decoder trained for 2,048 updates of 4,800 target presentations with cross-fitted count guidance for the first half. Temperatures came from development data. The five text sources contribute 256 windows each, three municipal archives contribute 616 meetings and seven textbooks contribute 880 modules. Each window scores 150 targets. Sources receive equal weight within each panel. The 180,000 paired bootstrap draws resample nine starts plus text blocks, shared months or within-book chapters. The [protocol](PLAN.md) requires eight favorable starts, intervals excluding zero after adjustment across 42 comparisons, and agreement on calibrated loss and log rank on all three panels. CSV contrasts report first minus second. Figures show savings.

The first attempt ran out of memory after 315 L4 seconds across eight jobs. The diagnostic hook retained graph tensors. Saving detached inputs before creating the hook eliminated retention in a CPU lifetime check. We preserved the protocol and restarted every fit. The new identity condition must reproduce all original traces and scores. The omission reference comes from the prior study.

[Scores](scores.csv) · [Intervals](tests.csv) · [Source means](sources.csv) · [Local geometry](geometry.csv) · [Audit](verify.log) · [Training](run.py)

Plotting requires only the tables. Full training and independent verification require local inputs and receipts omitted from this aggregate release.

The eight replacement jobs consumed 1,539 L4 seconds. All nine identity replays matched every saved trace and score. The independent audit reproduced 105 panel rows, 525 source rows and all 42 decisions. The largest recorded relative norm error was below 0.000001.
