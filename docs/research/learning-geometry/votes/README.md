# When a memory knows the answer, what does the model learn?

[Interactive experiment](https://www.raulv.dev/KAM/votes.html) · [Methods and reproducibility](METHODS.md) · [Formal results on corrections](moments/) · [Formal results on votes](probabilities/)

Suppose the model gives the next word only a one-in-a-thousand chance. Three other sites have continued the same two tokens, and one of them suggests the correct word. Giving those sites 15% of the vote raises the answer’s probability from 0.1% to 5.085%. It also leaves the model with **just 1.67% of its usual learning signal** on that example.

We tested whether that tradeoff matters. We trained two small readers with and without access to the same memory, then switched the memory on and off at prediction. Both readers did worse on their own after training with memory. Giving them access again hid most of the difference.

![Training and reading with three votes on Web and technical writing](results.svg)

## The same memory can obscure a training deficit

In each panel above, follow either line to see the effect of adding memory to a fixed reader. Compare the two dots on the left to see the difference training made to the standalone model. Each model saw the same 1,161,289 training targets. These are six paired starts and previously studied sources. We report all predictions, including rows with no memory.

Training the dot reader with memory increased its standalone cost by **20.52 [15.31, 25.97] bits per thousand Web bytes** and **17.80 [15.02, 20.67] on technical text**. Both effects held across all six starts. When both readers could consult memory, the excess costs shrank to 2.76 [−0.13, 5.73] and 2.55 [0.84, 4.29]. The Web difference with memory remains unresolved. Intervals account for the 20 planned comparisons.

The extra loss was concentrated on just 570 of 10,920 Web tokens and 1,488 of 34,863 technical tokens. On each of those tokens, at least one memory suggestion was correct. Together they accounted for 97.4% and 95.3% of the respective net excess standalone loss. We can explain exactly why restoring memory shrinks that difference.

Let $p$ be the reader’s probability of the observed token and $c$ its count among the three votes. Write the original loss as $t=-\log p$. On eligible examples the new loss and its derivative are

$$f_c(t)=-\log(.85e^{-t}+.05c),\qquad f'_c(t)=\frac{17p}{17p+c}.$$

When no vote matches, the extra loss is a constant. It cancels when comparing models and the gradient is unchanged. With a correct vote, the derivative is between zero and one. It shrinks each difference in loss between two fixed readers and multiplies the gradient that reaches the reader during training. The effect is strongest when the model finds the correct token surprising. A separate calculation on the first 16 batches per start found an average multiplier of 5.8% at initialization and 19.2% at update 216 on hits. This calculation concerns individual examples. It does not allocate the optimizer’s eventual parameter changes to particular examples.

The projected hinge reader had six extra parameters and showed the same pattern. No comparison demonstrated a benefit from the extra nonlinearity. Using weaker evidence during training also failed to separate the models reliably when both could access the two-token memory at test. The table codes use D or P for dot or projected hinge, then N, M or S for ordinary, two-token or one-token training and finally the corresponding choice at prediction.

[All training results](training/means.csv) · [Paired comparisons](training/decisions.csv) · [Loss breakdown](training/components.csv) · [Gradient measurements](training/weights.csv)

## Which part of the prediction improved?

Take three unrelated sites that previously supplied a continuation after the same two tokens. Those three continuations are the memory votes. The dot reader estimates the next token from the current passage. The two sources of evidence often disagree.

A logit adjustment multiplies each candidate probability by an exponential of its vote share, then normalizes. A probability mixture takes a weighted average of the two distributions. These choices differ even when the total probability placed on voted words agrees exactly. [Work through an example](probabilities/) or [try the probability triangle](https://www.raulv.dev/KAM/votes.html).

The rows below use the **same frozen dot readers**. We fit or calibrate the weight separately using other Web hosts. Perplexity is lower for better predictions. Technical is the equally weighted mean of four site log losses, exponentiated. The earlier Web score over 384 hosts uses a different denominator.

| At prediction | Web, 128 hosts | Technical, four sites |
|---|---:|---:|
| Reader alone | 229.60 | 239.41 |
| Logit adjustment with fixed calibrated strength | 216.81 | 230.78 |
| Logit adjustment with linear strength | 212.49 | 226.83 |
| Logit adjustment with a separate curve per input | 212.23 | 226.50 |
| Logit adjustment with curves and interactions | 212.03 | 226.69 |
| Constant probability mixture | 215.02 | 229.40 |
| Learned probability mixture | 211.09 | 226.16 |
| Half linear adjustment and half learned mixture | 210.81 | 225.77 |
| Learned mixture using weaker one-token evidence | 232.75 | 244.53 |

[Logit adjustments](tilt/means.csv) · [Mixtures](mixture/means.csv) · [Tilt decisions](tilt/contrasts.csv) · [Mixture decisions](mixture/contrasts.csv) · [Membership and choice](mixture/attribution.csv)

The linear rule saved 9.68 [6.44, 13.19] bits per 1,000 Web bytes and 8.43 [6.69, 10.19] on technical text over a calibrated constant. Both passed in six of six starts and after every individual source deletion. Multiplying pairs of clues only cleared the comparison against a linear rule on Web. The separate curves were competitive on both families. Allowing negative strengths showed no reliable additional benefit.

![How adjusting a vote changes prediction on the two text families](tilt/summary.svg)

Compared with a constant probability mixture, using a learned mixing weight saved 8.89 [5.92, 11.98] bits per 1,000 Web bytes and 6.91 [5.44, 8.43] on technical text. About 96% and 97% of these mean gains came from predicting whether the answer was among the proposed words. The rest came from assigning the relative probabilities inside that set. The learned mixture failed the comparison against the strongest separate-curve control, and the 50/50 blend failed to beat both components by the required margin. Neither passed the full rule.

On Web, swapping in weaker one-token evidence with the same learned mixture weights raised perplexity from 211.09 to 232.75, worse than the reader alone. This test changes both word identities and vote agreement. The bank stayed fixed throughout. In a separate exploratory analysis, the linear adjustment still helped at addresses absent from gate fitting and calibration. These accounted for 565 Web and 1,606 technical queries. Prior training exposure is possible. [See the breakdown](tilt/transfer.csv).

## What can the geometry tell us?

A signal can appear in a product of two clues before any single feature represents it. The [earlier curvature experiment](../decoding/) explains this on a small finite system. Turning that signal into a useful update requires a direction and a step size.

For a binary logit, a fixed proposed change h and a baseline probability p, write $M=\mathbb E[(Y-p)h]$ and $B=\mathbb E[h^2]$. The [finite weighted result](moments/) bounds the expected saving in nats from a step t by

$$tM-\frac{t^2 B}{8}\leq S(t)\leq tM.$$

The upper bound charges no penalty for the distance moved. The lower bound uses the largest possible logistic curvature. If the moment is only known up to an error radius, shrink its magnitude by that radius before using it. This guarantee needs a bound valid for the law on which the gain is claimed. It cannot be applied to a new publisher using a training moment alone.

In a [separate controlled study](synthetic/), the direction of a product was initialized from signed errors left by an additive fit. At update eight this saved .188 nats per answer on a mixed rule compared with a random start. At 96 updates the saving was .000014. The initialization changed when the model found the rule. A lasting gain was absent.

![Opposite initial directions end up predicting similarly](synthetic/signed.svg)

## What this tells us about information and learning

[Erdoğmuş and Príncipe](https://www1.ece.neu.edu/~erdogmus/publications/J043_SPM_ITLreview.pdf) motivate studying the distribution of errors. In the language experiment we trained with log loss and examined that distribution conditional on what the memory knew. In the controlled study, the sign of the error relative to a proposed feature mattered. These are different questions from measuring [kernel similarity and entropy](https://arxiv.org/abs/1301.3551). Two representations can have the same similarity structure and call for opposite corrections.

The text evidence supports using context to decide how much to trust memory on these sources. It does not establish stronger standalone pretraining, a KAM advantage over dot attention, or transfer to an untouched publisher. The comparison uses supplied token boundaries and a fixed reference bank with repeated addresses. The proofs apply to the finite mathematical settings stated in each folder.
