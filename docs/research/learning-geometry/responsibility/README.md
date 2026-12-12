# Who learned the pattern?

[Interactive derivation](https://www.raulv.dev/KAM/reader-training.html) · [Proof and assumptions](INTERPRETATION.md) · [Training protocol](PROTOCOL.md) · [All scores](AGG.json) · [Trajectories](TRAJECTORY.json) · [Count control](COUNTS.md) · [Edited prefixes](../binding/README.md)

**Almost all of the benefit was available at prediction time.** Imagine a dot-attention decoder seeing “the package” and “the method” in its prefix. A lookup can tally both words after “the”, or favor what followed a longer matching phrase. We tested what changes when this vote is added at prediction time, and what the decoder itself learns if the vote is also present during training. The actual experiment uses token IDs and includes spaces and fragments of words.

On Web, adding the fixed lookup to an ordinary dot decoder saved **188.457 millinats per token**. Training the decoder through that lookup saved another **6.316**. In this order of interventions, 96.8% of the log-loss reduction was available without retraining. Training with a simpler one-token lookup, then switching to the same composite lookup at test, captured 6.282 of the 6.316. That last distinction matters for interpreting what the model learned.

![On Web, the training benefit appears on misses and is offset by a loss on hits. Most of the total gain comes from the lookup at inference.](reader-learning.png)

## What changed in the predictions?

Lower perplexity is better. Each neural score is the exponential of mean token log loss across eight paired training seeds. In the two left columns, the first term describes the training objective and the second describes the prediction supplied to the grader.

| Training | At prediction | Web | JOSS |
|---|---|---:|---:|
| Ordinary dot | Bare | 43.420 | 53.531 |
| Ordinary dot | Composite | 35.962 | 42.199 |
| One-token dot | Composite | 35.737 | 41.865 |
| Rotated dot | Composite | 35.743 | 41.878 |
| Composite dot | Bare | 43.290 | 53.259 |
| Composite dot | One-token | 36.410 | 42.665 |
| Composite dot | Composite | 35.736 | 41.863 |
| Composite SiLU | Composite | 35.854 | 42.045 |
| Five-token counts | Interpolated counts | 26.486 | 35.697 |
| Two-token counts, descriptive | Interpolated counts | 20.404 | 26.075 |

The [simple count baseline](COUNTS.md) trained on the same transitions. Five preceding tokens were fixed as the primary depth. Two gave the best observed result among six depths. This is a serious limitation on any competitiveness claim. The full count model stores more than four million context and continuation pairs. The two learned decoders each have 631,038 trainable parameters. The storage, operations and update rules differ. A [separate packing check](../packed/README.md) showed that exact counts for two preceding tokens still beat both neural systems within their FP32 weight storage limit. The observed sweep informed that choice.

## Where did the training gain come from?

Hold the composite reader fixed at test. Compare dot trained through the composite with dot trained normally. Positive numbers are loss saved in millinats per **all** targets. Rows 1 through 3 form a partition. The two panels use different texts. No outcome was used to select a model.

| Does memory supply the target? | Web tokens | Web contribution | JOSS tokens | JOSS contribution |
|---|---:|---:|---:|---:|
| Yes | 22,966 | −2.259 | 34,879 | −1.396 |
| No, other continuations available | 30,424 | +2.505 | 50,416 | +3.444 |
| No earlier matching slot | 44,914 | +6.070 | 78,993 | +5.948 |
| **Total** | **98,304** | **+6.316** | **164,288** | **+7.996** |

In every seed, training with the lookup hurt hits and helped misses. The signs held with both query forms and with a lower bound on the decoder gradient. The partitions are descriptive. The Web total went from 0 at initialization through −9.205, −1.482 and +5.339 to +6.316 after 512 updates. The net improvement appeared late. This explains why looking at the endpoint alone hides a change of direction.

The longest match and the one-token reader differed in their mass on the actual target on only 4,004 Web tokens. Using that detail **at prediction** saved 18.680 millinats per all targets with composite training and 18.673 with one-token training. The difference of these two effects is just 0.007. This descriptive comparison tests whether training was necessary to make productive use of the lookup.

## Why the gradient changes

Let the decoder give the correct token probability p. The fixed reader gives it m and receives fraction a of the vote. Then q = (1−a)p + am. Differentiating the log loss with respect to any decoder weight gives

    gradient of −log q = [(1−a)p / q] × gradient of −log p.

On misses the multiplier is exactly one. On hits the reader takes part of the credit. Among the Web hits the mean multiplier for the composite-trained dot decoder rose from 0.041 to 0.539 between initialization and the final checkpoint. A model can shift which examples it fits without learning how to do a lookup. The [Lean proof](DecoderResponsibility.lean) covers this identity and the constrained binary optimum. It cannot determine how AdamW distributes improvements across other examples. [Move the two votes](https://www.raulv.dev/KAM/reader-training.html) to see why a decoder can become a better partner while worsening in isolation. Here the bare dot decoder actually improved by 3.001 millinats, descriptively.

This comparison builds on [pointer mixtures](https://arxiv.org/abs/1609.07843), [continuous caches](https://arxiv.org/abs/1612.04426) and [count and neural interpolation](https://aclanthology.org/D16-1124/). Our question is narrower. Does the extra precision of the training reader improve the learned model when everyone gets the same reader at test?

## What cleared the test?

In Web dot training, composite beat ordinary at fixed readout by +6.316 [4.243, 8.937]. Against the one-token training control the gain was +0.034 [−0.077, 0.124]. Against a rotated long match it was +0.186 [0.007, 0.403]. The latter interval excludes zero but falls short of the one-millinat practical margin. With composite training, replacing the dot query with a norm-restored SiLU query saved −3.292 [−8.084, −0.360]. No model passed the complete training rule or the incremental nonlinear rule. We do not infer equality.

Intervals use 24,000 paired resamples of seeds and whole hosts with percentile limits adjusted across 18 comparisons. The decision also requires agreement across all seeds. JOSS is a descriptive source change. Both datasets were opened before this study. The 227 JOSS papers use the [previously documented intake correction](../publisher/README.md). They contribute 164,288 tokens here, compared with 306,649 in the longer-context study.

## Evidence and scope

Each of 80 fits saw a single shared exposure of 2,097,152 labels from 16,384 windows across 3,887 Web host families. The two query forms differ only in the query transformation. All readers see at most the same 128 current tokens as the decoder. The mixture uses no reader if the final symbol has no previous slot, 8% at depth one, and 30% at depths two through four. Its two components vote equally. A one-token reader still uses that same depth-dependent mixing schedule.

Eight single-GPU runs and an independent repeat completed. All 16 arrays in the repeat were bitwise identical, as were the 50 recorded pairs of parameter and optimizer digests. An independent enumeration checked all 2,622,336 cached positions. The study found no exact shared 32-token spans across train, Web and JOSS. This check does not exclude shorter or approximate overlap.

The [decoder](decoder.py), [lookup](lookup.py), [training code](run.py), [CPU checks](fixture.py), [count estimator](counts.py), [reducer](reduce.py) and [decomposition](decompose.py) document the calculation. Run the CPU checks with PyTorch and NumPy using `python -B fixture.py cpu`. The [aggregate verifier](../verify.py) checks the released numbers. The original runners and reducers also require private tapes, group sums and receipts in the study layout. They are included for inspection. No individual text or predictions are released.
