# Does learning when to copy help predict the next token?

[Training protocol](NATIVE_CREDIT_PROTOCOL.md) · [Training losses and virtual updates](receiver_checks/credit_core.py) · [Measured results](NATIVE_CREDIT_RESULTS.json) · [Figure code](native_credit_plot.py) · [Mathematical derivation and Lean proofs](CREDIT_GEOMETRY.md)

**The decoder improved its average prediction of whether the next token was in memory. The overall next-token gain was too small and inconsistent to pass the test.** On FineWeb-Edu, standalone perplexity moved from 35.5759 to 35.5732. The learned probe missed both primary comparisons. This result limits what we can infer about pretraining from earlier gains with the memory reader attached.

![The shared probe improves average hit-or-miss prediction, while the within-class score worsens. Two seeds have this trade-off on all three panels and one seed reverses it. Weighting either term twice hurts overall on FineWeb-Edu. The gradients partly oppose each other on a fixed batch.](native-credit.png)

## One token, two losses

Suppose the model puts 60% probability on all remembered words together and gives one of those words a 20% share. That word has probability $0.60\times0.20=0.12$. Raising the first number to 70% while lowering the second to 15% makes the word **less** likely at $0.105$.

For an observed token $y$, let $C$ be the remembered set on a hit and its complement on a miss. Write $m=p(C)$ for the decoder's forecast of the observed class. Ordinary next-token loss is exactly

$$
-\log p(y)=\underbrace{-\log m}_{\text{hit or miss}}+\underbrace{-\log[p(y)/m]}_{\text{which token within that class}}.
$$

The split covers every token. The second term includes selecting among words **outside** memory on a miss. All gains below subtract the intervention's loss from ordinary training loss, in millinats per token. Positive values are better. Rounding can affect sums.

## What the six training runs per seed changed

Each run continued the same decoder and AdamW state for its seed from update 8,704. All six saw ordinary next-token loss on the same 128 ordered batches, totaling **124,154 training labels per run**. Checkpoints at 0, 8, 32 and 128 additional updates correspond to 0, 7,800, 31,163 and 124,154 labels. We fixed the final checkpoint before scoring.

The **shared** probe adds a binary loss for whether the target is in the prefix-visible set. It starts at the decoder's own membership log odds, with gradients stopped through those odds, and adds a zero-initialized affine read of the last normalized hidden state. Only the hidden-state route carries this extra gradient to the decoder. The **stopped** control cuts that route. The **shuffled** control moves labels cyclically within each batch, grouping by probability bins of width 0.1 and powers of two in support size. This changed 30.64–30.94% of labels across seeds. The bins can drift as the models diverge. Two direct controls add a second copy of one of the ordinary loss terms.

The table evaluates the decoder **without** the probe and memory reader on 53,999 tokens from 64 FineWeb-Edu development hosts disjoint from the continuation updates. The last column separately reattaches the same reader for each arm at a given seed and checkpoint. Its six weights came from the ordinary decoder trajectory. This checks compatibility with a fixed reader.

| Training objective | Hit or miss | Within class | Standalone gain [95% interval] | Standalone perplexity | With reader, gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 0 | Reference | 35.5759 | 0 |
| Stopped probe | 0 | 0 | Exact replay | 35.5759 | 0 |
| Shared probe | +0.165 | −0.089 | +0.076 [−0.034, +0.189] | 35.5732 | +0.081 |
| Shuffled probe | −0.127 | +0.233 | +0.106 [−0.024, +0.234] | 35.5721 | +0.083 |
| Double hit-or-miss loss | +15.881 | −22.935 | −7.055 [−8.497, −5.643] | 35.8278 | −3.461 |
| Double within-class loss | −19.096 | +14.173 | −4.922 [−6.316, −3.520] | 35.7515 | −4.921 |

The shared probe improved hit-or-miss loss by +0.165 [0.122, 0.209] on average. The within-class gain was −0.089 [−0.194, +0.021]. After eight updates the trade-off was larger at +0.383 and −0.696. By step 128 the shared head had mean parameter norm 0.204. The stopped head reached 0.211 while the decoder's weights, optimizer fingerprints and evaluation scores exactly matched ordinary training at all four checkpoints. The probe can learn even when the decoder gets none of its signal.

## What transferred across the opened panels?

| Shared probe versus ordinary | Tokens | Sampling units | Hit or miss | Within class | Standalone gain [95% interval] |
| --- | ---: | --- | ---: | ---: | ---: |
| FineWeb-Edu | 53,999 | 64 hosts | +0.165 | −0.089 | +0.076 [−0.034, +0.189] |
| APNIC | 68,510 | 44 publication dates | +0.164 | −0.082 | +0.081 [−0.024, +0.188] |
| DataCite | 36,896 | 31 publication dates | +0.247 | −0.318 | −0.071 [−0.187, +0.041] |

Panel B reveals a descriptive pattern that the averages hide. Seeds 1101 and 1102 improved the event forecast and increased within-class log loss on all three panels. Seed 1103 did the reverse on all three. These are the **same three fits** reused across sources. The nine points are dependent. All three panels had already been opened in earlier work. No new publisher entered this test.

The shared probe had to beat both ordinary and shuffled training by at least 0.5 millinats on every web seed, with both paired interval lower bounds above zero. Its standalone gains against ordinary training were +0.02654, −0.29937 and +0.49998, all below the threshold. Against shuffled training the mean was −0.031 [−0.138, +0.082]. It beat each direct doubling control on this panel, but both controls hurt relative to ordinary training.

The two safety margins passed on average. The web gain with the reader was +0.081 [−0.002, +0.164], and the standalone gain on 15,794 misses was +0.170 [−0.044, +0.377]. Both means exceeded the allowed floor of −1. The separate requirement of positive mean standalone gains on both external panels failed on DataCite. **No objective advanced to fresh confirmation.**

## How can the gradients conflict?

The [output geometry](CREDIT_GEOMETRY.md) puts the two logit gradients at a right angle under the categorical Fisher cometric. In parameter space, the transposed decoder Jacobian mixes those directions. Panel D measures the gradients of the two **ordinary loss terms** along the shared trajectory on one fixed fitting batch. The separately trained probe has its own gradient.

All 12 shared measurements had negative cosine. Across the three seeds the mean Euclidean cosine moved from −0.234 to −0.322, −0.372 and −0.221. Weighting the inner product by the reciprocal square root of the stored, bias-corrected second moments with Adam's stabilizer gave −0.255, −0.403, −0.408 and −0.296. Ordinary training alone also reached a mean weighted cosine of −0.408 at step 32. The opposition already exists without the auxiliary task.

At step 32, seed 1103 had weighted cosine −0.464. Treating these measured gradients as exact, the [sharp angle bound](CREDIT_GEOMETRY.md#what-a-measured-cosine-certifies) implies a squared stretch ratio of at least **2.73** on that batch's two-dimensional plane under the corresponding common linear map. This uses separate output coordinates for each batch position and a fixed pre-step metric. It describes local geometry. It cannot establish a causal mechanism for the endpoint losses or a condition number for the full optimizer.

As a separate local check, we cloned the current weights and moments, took ordinary and auxiliary AdamW steps on the fixed batch, and compared their next-token losses on a second, excluded batch. First-order predictions matched the observed sign in all nine nonzero shared comparisons after initialization. Seven of those steps favored the auxiliary loss and two favored ordinary training. The shared probe starts at zero, yielding identical decoder steps at initialization. Both probe batches come from the historical fitting archive.

## Scope and reproduction

The runs used matched RTX PRO 6000 devices, decoder learning rate 0.00003, probe learning rate 0.001 and gradient clipping at norm one. Every decoder update exceeded the clipping threshold before rescaling. Backward compute and gradient norms varied across arms. The three probe arms matched head capacity and update counts. The [result file](NATIVE_CREDIT_RESULTS.json) records job IDs, input hashes, checks, seed effects and endpoint decisions.

Each 95% interval uses 4,000 paired resamples of whole hosts or publication dates, weighting by token count and keeping the three seeds together. The uncertainty is conditional on these seeds and sources. These short continuations do not establish a general pretraining advantage, a gain over matched dot attention, or an advantage for a new optimizer.

Run `python3 native_credit_plot.py` beside `NATIVE_CREDIT_RESULTS.json` with NumPy and Matplotlib. The script checks the split of every reported standalone gain, verifies the direction of all nine endpoint trade-offs and plots the four measured checkpoints.
