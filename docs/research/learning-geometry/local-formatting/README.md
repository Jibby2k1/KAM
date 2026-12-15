# A tiny memory for formatting transferred where targeted training failed

On 384 Mathlib modules we tested two ideas. Should the neural model skip the loss for repeated spaces when a specialist will predict them? **The training change failed the transfer test.** Should the specialist update its beliefs while reading? **Yes on this source.** The effect was concentrated in 943 positions where a run of multiple standalone spaces ended.

![How the specialist adapts](adapt.png)

## First, the original prediction test

These small decoders were trained on Reuters and BillSum, then scored on formal mathematical source code. Lower perplexity is better. Accuracy means the highest probability token was correct. Neither metric evaluates theorem proving. Perplexity exceeded 3,000 even for the improved models. Absolute prediction quality on this source is poor.

| Training and prediction | Dot PPL | Dot accuracy | Paired query PPL | Paired accuracy |
|---|---:|---:|---:|---:|
| Ordinary | 3702.25 | 7.464% | 3699.66 | 7.461% |
| Ordinary + fixed specialist | 3660.41 | 7.862% | 3657.00 | 7.852% |
| Skip repeats + fixed specialist | 3674.28 | 7.773% | 3679.17 | 7.793% |
| Matched random omission + fixed specialist | 3575.16 | 7.871% | 3577.02 | 7.873% |

The [fixed specialist](../space-specialist/) uses training counts, run length and the preceding token. With this rule in place, skipping repeat losses cost 3.78 millinats per target for dot and 6.04 for paired queries versus ordinary training. Compared with matched random omission the costs were 27.35 and 28.16. All four adjusted intervals include zero. Only 6 of 16 starts per architecture beat the original unmodified model with the full intervention. The specialist alone helped 13 starts in each architecture but both intervals crossed zero. Zero of eight primary tests passed. Directory resampling gave the same decisions. Excluding 17 windows with short overlaps left the signs of all eight estimates unchanged.

## What the model learned while reading

The secondary comparison was fixed after seeing source frequencies and before scoring the parent results. Start each 150-target window with equal weight on the fixed specialist and a local predictor. The latter keeps two pairs of counts, one for the first space and one for later spaces. It observes each outcome only after predicting it. Each specialist's weight becomes proportional to the probability it assigned to the observed decisions. The neural distribution among remaining tokens stays unchanged. [Worked example and Lean proof](DERIVATION.md) · [Why the mixture can lose at most one bit per window against either member](../sequence-trust/)

Compared with fixed counts the mixture saved **51.26 millinats per target** [44.26, 57.12]. This is a 5.0% perplexity reduction for any decoder using those same fixed counts. It cost 0.67–3.47 millinats on each of the [four earlier panels](HISTORY.md). The local predictor alone did slightly better on Mathlib, saving 52.86 [45.94, 59.06]. Separating first and later spaces added just 2.99 [1.56, 4.78] over pooling them. That falls below our five-millinat threshold. Most of the gain was available from simple local counts.

### Where the gain came from

A follow-up split by observed outcome explains the direction. Each contribution below uses all 57,600 targets as denominator. The fixed probability column averages forecasts *conditional on the listed outcome*. It is descriptive.

| Current space | Next event | Count | Fixed probability of another space | Mixture saving, millinats |
|---|---|---:|---:|---:|
| First | Repeat | 955 | 96.1% | −14.58 |
| First | Exit | 4,799 | 31.7% | +9.65 |
| Later | Repeat | 1,046 | 98.2% | −3.92 |
| Later | Exit | 943 | 90.9% | +60.11 |

At the 943 later exits the fixed specialist was often confident the run would continue. These exits alone saved more than the entire net gain. In a post hoc comparison, adding the mixture to an ordinary decoder lowered dot perplexity from 3702.25 to 3477.51 and paired perplexity from 3699.66 to 3474.27. All 16 starts improved in both cases. These values use exact sequence factorization up to rounding. We cannot reconstruct adaptive top-1 accuracy from the saved losses.

## What about two neural experts?

The separately specified [sequence mixtures](../sequence-trust/) also improved prediction. Mixing ordinary and targeted models independently for the continuation decision and the conditional remainder reduced perplexity to 3442.76 for dot and 3445.27 for paired queries. This beat tying the two decisions together by 16.91 and 17.19 millinats. The matched two-model controls compared the tied mixture with two ordinary or two targeted models. None of ten contrasts passed. The independent mixture was outside those controls. We cannot claim that heterogeneous experts are necessary or that nonlinear attention wins.

## Scope and verification

[Source](https://github.com/leanprover-community/mathlib4/tree/37df177aaa770670452312393d4e84aaad56e7b6) · Mathlib v4.23.0, one theorem or lemma prefix per module, 25 areas and 254 directories. No shared contiguous 32-piece span with 445,974 historical sequences was found. The source was previously used for formal work. Shared authors, imports and shorter fragments remain possible. No code samples released here.

We verified training records and prior scores for 96 fits over 16 starts. HPG used 15 Joel Harley jobs and ten SPS jobs, 778 L4 seconds. Primary tests required at least five millinats saved, a positive adjusted lower bound and 13 favorable starts each. Intervals use 50,000 paired bootstrap draws over starts and areas, adjusted within families by Bonferroni at 95%. The local delta is identical across starts and uses area resampling alone. Its four comparisons are secondary. The two-model comparisons use eight adjacent seed pairs, requiring seven favorable pairs. The post hoc comparison to raw and binary mixture predictions adjusts over four contrasts. We independently reproduced the local likelihoods by integrating the smoothed count rule, checked future-suffix perturbations and verified the paired differences.

[Primary metrics](metrics.csv) · [Primary decisions](gates.csv) · [Adaptive comparisons](math.csv) · [Outcome split](events.csv) · [Post hoc bridge](bridge.csv) · [Sequence metrics](mathscore-metrics.csv) · [Sequence decisions](mathscore-gates.csv) · [Two-model controls](mathscore-controls.csv) · [Plot script](plot.py)

CSV losses use nats. D is dot, O paired queries. A is ordinary training, T targeted omission, S sham. Edit 1 uses fixed counts. F is fixed, U pooled local, H phase-specific local and M the F/H mixture.
