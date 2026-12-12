# Why does a simple gate lose its early lead?

[Independent publisher comparison](GATE_CUES.md) · [Checkpoint results](CUE_TRAJECTORY.json) · [Changes in absolute loss](CUE_AGE_CHANGE.json) · [Midpoint theorem](CUE_MIDPOINT.md) · [Trajectory plot](gate_trajectory_plot.py) · [Mismatch plot](gate_mismatch_plot.py)

**The learned features caught up on all three sources. The simpler gate also got worse on all three.** Tracking the absolute loss of each gate reveals both changes.

We went back to the same checkpoints and evaluation sources to understand the earlier [two-input experiment](GATE_CUES.md). All three panels had already been examined. These are paired exploratory measurements. The independent publisher result stands separately.

![Three checkpoint trajectories showing the simple gate's shrinking advantage, followed by the midpoint forecasts and how much each model copied.](../demo/gate-trajectory.png)

## What changes during learning?

The starting checkpoint had already trained for 8,704 steps. We continued the native decoder for another 128 updates. We saved its state at 0, 8, 32 and 128 additional steps, corresponding to 0, 7,800, 31,163 and 124,154 more token predictions. The continuation used 1,024 windows from 547 hosts in a fixed order after 16 earlier monitor hosts were excluded.

**Training exposure audit.** Of those 1,024 windows, 910, 899 and 921 per seed had already appeared during the preceding 512 updates. The 124,154 predictions count training exposures. The curves therefore measure adaptation with substantial reuse. We found no matches to the three evaluation panels in the recorded training windows or host families. The Web hosts had been monitored during development and both publishers had been scored previously. [See the follow-up training controls](DECODER_TEACHER.md).

At each checkpoint we trained a fresh gate for each of two ways of summarizing memory. Each gate had the same full budget, even at the starting checkpoint. Both predicted a mixture of the current decoder and the same edited memory votes. Neither trained the decoder. The **Peak** gate saw the largest vote and the sum of squared votes. The **learned** gate saw entropy and disagreement computed from a distribution over remembered words. Six coefficients changed that distribution as training proceeded. They started at zero.

For each seed and checkpoint, both gates fitted on 109,449 targets from 128 web hosts and calibrated on 57,173 targets from 64 other hosts. Both kept all 14 coefficients, 13 independent training directions and full calibration strength. **Half** averaged their predicted copy shares before scoring each word. It did not select a weight.

## Compare absolute and relative progress

Each entry below gives the decrease in log loss from the warm start to the last checkpoint in millinats per total target. Positive means better at the end. Brackets give ordinary paired 95% intervals conditional on three fitted seeds.

| Predictor | Web diagnostic | APNIC | DataCite |
|---|---:|---:|---:|
| Decoder alone | +2.672 [0.948, 4.441] | +3.532 [1.888, 5.220] | +0.088 [−4.186, 6.328] |
| Fixed copier | −2.784 [−3.840, −1.728] | −4.297 [−5.491, −3.085] | −3.923 [−5.906, −1.440] |
| Learned | +7.433 [5.205, 9.849] | +3.842 [2.390, 5.373] | +5.099 [1.696, 9.420] |
| Peak | −2.350 [−3.485, −1.218] | −4.804 [−6.061, −3.560] | −5.256 [−6.806, −3.598] |
| Half | +2.448 [0.855, 4.120] | −0.577 [−1.870, 0.766] | −0.782 [−3.024, 1.792] |

The Peak advantage shrank in every seed on every source. At the end the Peak point estimate was still better on all three, with a clear separation from learned cues only on DataCite. Half beat both endpoints on Web and APNIC at that checkpoint. Its gain over Peak on DataCite was +1.479 [−0.274, +3.494]. On APNIC, Half looked better relative to Peak while its own change across time was unresolved.

## What closed most of the gap?

We ran a retrospective control on the saved predictions. At each checkpoint we took the same distribution over memory words **before** the six learned coefficients changed its shape. We computed the same entropy and disagreement on that base distribution, then fitted the gate again. This control sees exactly the same decoder, edited output votes, other inputs and training budget. The learned weights are used here to compute two inputs. They never replace the output votes.

At the warm start all six coefficients were zero. The control reproduced the starting summaries and scores. Later, the learned summaries became more useful than the base summaries. Most of their measured benefit had appeared by update 32.

| Gain from the learned change in shape | Warm | +8 updates | +32 | +128 | Paired 95% interval at +128 |
|---|---:|---:|---:|---:|---:|
| Web diagnostic | 0 | 4.086 | 8.251 | 8.802 | [7.196, 10.800] |
| APNIC | 0 | 3.099 | 7.014 | 7.422 | [6.537, 8.376] |
| DataCite | 0 | 5.179 | 8.449 | 8.453 | [5.986, 11.703] |

To see how that relates to the earlier lead, call the three losses $L$ for learned, $B$ for base and $P$ for Peak. Then $L-P=(B-P)-(B-L)$. The shrinkage of the lead splits exactly into the decrease in $B-P$ and the growth of $B-L$.

* On Web, 8.802 of the 9.784 millinats came from the second term, about **90%**.
* On APNIC, the second term contributed 7.422 of 8.646, about **86%**.
* On DataCite, it contributed 8.453 of 10.355, about **82%**.

These percentages divide paired mean changes. They describe one reference choice and one observed training path. They do not identify a universal share caused by a particular parameter, or establish that the trained summaries beat Peak. The [base comparison](CUE_UNTILTED.json) checked 180 new optimization starts and 60 reused ones. The original final control reproduced its earlier grouped scores.

## Why the blend gained ground

Let $D$ denote learned loss minus Peak loss. Let $J$ be the bonus from averaging probabilities compared with averaging their log scores. With losses $L$,

$$
J=\frac{L_{\rm learned}+L_{\rm peak}}2-L_{\rm half},
\qquad
L_{\rm peak}-L_{\rm half}=J-\frac{D}{2}.
$$

The [midpoint identity](CUE_MIDPOINT.md) measures the bonus from disagreement in the probabilities assigned to the observed words. A blend can catch up to the better endpoint simply because the weaker endpoint improves relative to it.

On the Web diagnostic, the simple gate's lead fell from 10.585 to 0.801. Half of that change is 4.892. The bonus changed by −0.094. Subtracting the two effects gives **+4.798** for the change in Half's advantage over Peak. The other sources tell a similar story.

| Change from warm to final | Web diagnostic | APNIC | DataCite |
|---|---:|---:|---:|
| Peak advantage $D$ | −9.784 | −8.646 | −10.355 |
| Midpoint bonus $J$ | −0.094 | −0.095 | −0.703 |
| Half advantage over Peak | +4.798 | +4.227 | +4.474 |

The bonus was stable within uncertainty on Web and APNIC and fell on DataCite. Increased disagreement is unnecessary to explain the change in relative standing.

## Can the last gate work on the first checkpoint?

We took the final coefficients, calibration strength and standardization and applied them to inputs computed at each earlier checkpoint. The gate with learned inputs lost 41.46, 60.65 and 83.75 millinats per target at the warm start compared with a fresh fit. The corresponding costs for Peak were −0.067, +0.415 and +0.531. This retrospective intervention uses later weights. It tests sensitivity to changing inputs and calibration. It does not measure a deployable online algorithm.

![Prices of applying the last fitted gate to earlier checkpoints, separately for both input choices.](../demo/gate-mismatch.png)

## Measurement and scope

We used the same 53,999 targets from 64 diagnostic hosts, 68,510 targets from 44 APNIC groups and 36,896 targets from 31 DataCite groups at each checkpoint. We carried all checkpoints and seeds 1101, 1102 and 1103 together in 24,000 whole-host or date resamples per panel with PCG64 seed 731952, recomputing the token denominator each time. Intervals are unadjusted and do not represent variation over new runs.

The nine earlier GPU replays checked the decoder, optimizer, continuation counts, membership masks and group alignment against the original records. The existing terminal predictions were reused. The main comparison checked 360 new numerical starts and 120 reused starts across four output families. The reported gate pair uses the original votes. All passed the [stationarity checks](GATE_FIT.md). The final grouped losses matched the earlier run. An independent reduction reproduced all 1,617 trajectory fields within $10^{-11}$. Aggregate scores and figures are public. A full refit requires the private model and data records.

This experiment measures readouts as the underlying model changes. It cannot show that the gate improved decoder training. The held study and this retrospective trajectory also leave the comparison with matched dot attention open.

[Subsequent intervention](GATE_TRANSPORT.md) · The six learned weights still help when we put them on the starting decoder and fit the gate again. Much of the penalty for moving a fitted gate comes from changes to how its inputs are scaled.
