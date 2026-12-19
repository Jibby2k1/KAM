# Why an accurate system can learn the wrong first choice

[Interactive experiment](https://www.raulv.dev/KAM/compensation.html) · [Methods and limitations](METHODS.md) · [Previous study](../votes/)

Give an ordinary language model access to a memory of earlier examples. Predict the next word using 85% of the model and 15% of the memory. The same lookup that helps the combined system can reduce what its reader learns to do alone. There are two possible reasons. Perhaps training has slowed down. Or perhaps the loss rewards a different answer.

## Start with a world where we know the truth

Let word A occur 55% of the time. The memory always suggests A. With 15% of the prediction already assigned to A, the reader has to supply 40 percentage points from its remaining 85. That requires **8/17, or 47.06%**. The combined prediction is exactly calibrated. Take away the memory and the reader favors B.

![Learning curves under ordinary training, training with memory and two controls](population/training.svg)

Giving both possible answers the same smaller learning weight still led to 55%. The mixture reached 47.06%. Training on the average of the standalone and combined losses reached 51.61%. This last approach restored the first choice but left a calibration error. The optimum switches sides at exactly **10/33** of the loss on standalone prediction. This number depends on the chosen frequencies.

[Derive the threshold](partial/) · [General finite-vocabulary optimum](optimum/) · [Reproduce the experiment](population/)

## What changes when memory is informative?

Now let A be correct 80% of the time. The bank also suggests A 80% of the time. Keep both frequencies fixed and vary how much the vote tells us about this particular answer. Define reliability as the increase in the true chance of A when the vote changes from B to A.

![Two readers with different access to the vote](population/reliability.svg)

With no relationship, a reader that knows the vote learns to push **against** it. With a 15-point relationship and a 15% memory share, the reader predicts 80% either way. The combined forecast is 68% after B and 83% after A, exactly the two true probabilities. At that point the vote contains .01032 nats of information about the answer. The optimal reader’s own output is constant, so it carries none of that information.

For an interior solution, the change in the optimal reader’s probability per change of vote is

$$\frac{\text{reliability} - \text{memory share}}{1 - \text{memory share}}.$$

A negative slope means compensation. A positive slope means reinforcement. The [calculation for a reader unable to see the vote](population/) has a different form. These examples hold the probability law fixed and solve it exactly. On real text we cannot see that law. We can still change how the model learns, then intervene on its inputs.

## The same weight, assigned to different examples

On text we held the starting model and every batch fixed. We saved the learning weight that mixing assigned to each token over 216 updates. Then we changed where that weight went. The **uniform** control gave each eligible token its batch average. The **reassigned** control shuffled weights among eligible targets of similar frequency and difficulty. It kept the same total and distribution and moved about three quarters of the reductions onto positions where the lookup missed.

![Results of redistributing learning weight with memory removed at prediction](results.svg)

The dot reader trained with memory paid 20.52 extra bits per 1,000 Web bytes when tested alone. Reassigning the weights recovered **16.44 [11.59, 21.50]**, or about 80% of that deficit. On technical writing, it recovered **14.55 [11.97, 17.22]** of 17.80 extra bits, about 82%. Every paired start favored reassignment in both families. The projected hinge reader gave the same qualitative result.

The uniform control closed nearly the whole gap. Its remaining difference from ordinary training failed the decision rule on both panels. These controls isolate how the weight is distributed. They require another model’s training trajectory. They do not provide a free improvement in pretraining.

The halfway loss is available during training without a reference model. It improved predictions over mixed training with memory both present and absent. With memory removed it still cost **5.55 [3.38, 7.81]** extra bits per thousand Web bytes and **4.72 [3.56, 5.91]** on technical text relative to ordinary training. With memory available, the slight improvement over ordinary training missed the full decision rule. No projected hinge advantage passed. The [score table](training/means.csv) includes perplexity, token accuracy and breakdowns for both checkpoints.

[All 36 comparisons](training/decisions.csv) · [Protocol and replay tolerances](METHODS.md)
## Why half the gradient can be far from half the step

On the first batch, training the halfway model averages the ordinary and mixed gradients at the same starting point. AdamW then maps a gradient coordinate g to a change proportional to $-g/(|g|+\epsilon)$, apart from the decay shared by all three. For large magnitudes compared with the stabilizer, this change depends mainly on the sign.

![Opposing signs separate the first steps](adam/sign.svg)

In the dot reader, 2.91% of gradient coordinates changed sign between the two objectives. Those coordinates contributed 20.12% of squared gradient separation and **99.75% of squared separation between first steps** under the analytic update. This is an exploratory calculation on the same gradients. Changing the stabilizer in the figure does not retrain a model.

The [formal bound](adam/) compares the halfway update with the midpoint of the two endpoint updates. Its distance from that midpoint must be less than half the distance between the endpoints when they differ, but can approach that limit. On the first dot update the analytic ratio was 98.23% on average. This is a distance in parameter space. It does not tell us how far apart two forecasts are.

![Angles and halfway distances during training](adam/movement.svg)

[First-gradient measurements](adam/sign-aggregate.csv) · [Training trajectories](adam/trajectories.csv)

At update 64 the mean relative distance from the midpoint was 31.45%. At 216 it was 31.38%. These later measurements use displacements from initialization. The sharp first-step bound concerns a common starting point with no optimizer history. It need not hold after the models follow different paths.

The share of squared distance between ordinary and mixed training also moves across the network. Input embeddings and positions accounted for 0.73% of the initial gradient gap, rising to 62.71% of the parameter gap at update 216. The first quantity concerns gradients and the second concerns saved weights. Distances alone cannot establish which part of the model causes a change in predictions.

![How the separation between training conditions moves across model regions](adam/layers.svg)
## Did the model learn to counteract the exact lookup key?

A reader may learn that a word is overrepresented in memory. Or it may learn **which pair of preceding words** causes memory to suggest it. To separate these possibilities, we froze the earlier readers, disconnected memory, and changed just one input token. We used no correct answers to choose or score these edits.

For each prefix ending in s,b,c we found another token d such that b,c and d,c both had evidence but different suggestions. We measured how strongly the bare model’s scores moved toward the corresponding suggestions. We then changed the very same token one place earlier. This preserved the token multiset and left the final pair unchanged in the control comparison.

![Two edits with the same tokens in nearby positions](swap/contrast.svg)

The dot reader trained with the mixture showed a drop of **2.475 millinats** in the Web response to the key edit relative to ordinary training. Moving the edit one position earlier reproduced 2.403 millinats of that drop. The difference was only .073 [−.016, .164]. On technical writing, the corresponding difference was .005 [−.037, .047]. Projected hinge gave a similar result.

All four direct comparisons passed. None of the twelve additional comparisons separating the key from the earlier edit, weaker memory and rescaling passed. In the dot reader, even the ordinary response before subtracting the mixture-trained response was nearly equal at the two positions. This test gives little evidence for a correction specific to the exact lookup key. It cannot establish that the network ignores word order generally. The edits also change recency and naturalness.

[Coverage](swap/support.csv) · [Hidden and output contributions](swap/means.csv) · [All intervention decisions](swap/decisions.csv)
## Would this test detect an explicit preference for word order?

After seeing the small differences, we tested the same 9,398 prefixes on earlier models trained with a known positional preference. One head in the first block multiplied the unnormalized attention weight for the chosen position by 32. We measured the response at the lookup key minus the response one position earlier. Positive values favor the token immediately before the last one.

| Dot reader, millinats per contrast | Web | Technical |
|---|---:|---:|
| No preference | 0.140 | 0.026 |
| Favor current token | 0.192 | 0.037 |
| Favor previous token | 50.659 | 21.526 |
| Same trained model, previous-token preference switched off | 0.133 | 0.057 |
| Favor two positions back | −2.296 | −0.616 |

**Switching off the preference at frozen weights** reduced the difference by 50.525 [37.456, 67.010] on Web and 21.469 [19.025, 24.013] on technical writing. The test can detect a strong position preference. Training with that preference did little to preserve this response once we removed it. Favoring the earlier position failed the full reversal test. Only four out of six starts favored the reversal on each panel. The projected hinge reader responded much like dot.

This follow-up measures sensitivity. It is separate from the original natural prediction comparison, where favoring the previous token helped slightly but missed the two-panel improvement threshold. The earlier Web comparison covered 384 hosts, whereas this intervention uses 128.

[Response and control means](position/means.csv) · [22 follow-up comparisons](position/decisions.csv)
## What the experiments establish

The controlled examples show how memory can change the prediction that minimizes the loss. The text experiment shows that **which tokens lose learning weight matters**. In a separate input intervention, most of the response was shared with an earlier position. That leaves the exact representation underlying the text effect unresolved. No result here establishes superiority over matched dot attention or generalization to an untouched publisher.
