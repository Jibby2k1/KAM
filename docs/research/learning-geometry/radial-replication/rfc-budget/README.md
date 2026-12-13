# What happens after two more training passes?

On 153,600 held-out targets from 1,024 RFC abstracts, signed training beat both controls for both local scorers after two passes. At four passes, local dot still passed, while local radial’s rank advantage over plain attention was uncertain. No shared full-prefix win or change in the training effect was established. Four-pass local dot reached perplexity 155.42 with signed training versus 156.54 when clamped throughout. A two-token count reference had higher perplexity (162.44) but better top-one accuracy (14.64% versus 13.35%).

## Extra training helped more than the architecture change

Local dot with signed training improved from 168.12 perplexity after two passes to 155.42 after four. That is a 7.6% reduction. At the four-pass checkpoint the reduction from changing the training rule alone was 0.72%. These are different comparisons. The first requires twice the training tokens. The second keeps the training budget fixed.

![Absolute perplexity at both checkpoints](absolute.png)

| Attention | Passes | Plain PPL | Always clamped PPL | Signed training PPL | Signed training top-one | Saving vs always clamped [adjusted interval] |
|---|---:|---:|---:|---:|---:|---:|
| Local dot | 2 | 169.50 | 169.46 | 168.12 | 12.72% | 7.93 [5.04, 11.38] |
| Local dot | 4 | 156.52 | 156.54 | 155.42 | 13.35% | 7.19 [3.16, 11.83] |
| Local radial | 2 | 169.42 | 169.40 | 168.51 | 12.75% | 5.23 [2.54, 7.70] |
| Local radial | 4 | 156.50 | 156.54 | 155.83 | 13.37% | 4.59 [1.24, 7.96] |
| Full dot | 2 | 185.56 | 185.54 | 185.29 | 11.72% | 1.37 [-1.07, 5.20] |
| Full dot | 4 | 171.49 | 171.50 | 171.08 | 12.14% | 2.44 [-0.38, 6.26] |
| Full radial | 2 | 185.13 | 185.07 | 184.71 | 11.81% | 1.95 [-0.41, 6.94] |
| Full radial | 4 | 170.46 | 170.43 | 169.94 | 12.23% | 2.86 [0.07, 7.77] |

All gated models here use clamped inference. Savings are millinats per token. The 24 jobs completed 288 trajectories in 20,204 L4 seconds. We compared the same models at two checkpoints. We independently reproduced the 960 paired cells, 40 estimates and 80 adjusted interval endpoints.

## Why the four-pass decision differs

The local radial model saved 4.33 [0.72, 7.87] millinats over plain attention at four passes. The corresponding improvement in mean log rank, multiplied by 1,000, was 1.89 [−0.27, 3.61]. The loss criterion passed and the rank criterion did not. The change in advantage over always-clamped training was −0.74 [−2.65, 0.78] millinats for local dot and −0.64 [−1.99, 0.66] for local radial. Both include zero. This leaves persistence across both scoring rules and decay unresolved.

Full-prefix radial passed the comparison against clamped training at four passes, but its advantage over plain attention remained uncertain. No full-prefix setting passed both comparisons. Removing any one of 238 working group labels left the local dot four-pass saving over clamped training between 7.04 and 7.32 millinats. Removing any publication month left it between 7.13 and 7.24.

![Paired comparisons with the two controls](budget.png)

## A simpler predictor still guessed more tokens correctly

The [two-token reference](counts/PLAN.md) used the same distinct training examples once. It estimates the next token from the previous two, borrowing evidence from shorter histories when counts are sparse. The smoothing rule came from an earlier experiment. We added this descriptive reference after submission and before opening neural scores. It has no model-selection role or claim of matched compute.

Its [calibrated scores](counts/scores.json) illustrate why we track more than one metric. Local dot after four passes assigned more probability to the observed token on average in log space, but its most likely token was correct less often. The count model also had better mean log rank (3.105 versus 3.168) and reciprocal rank (0.235 versus 0.220). Four-pass signed local dot had slightly lower top-one accuracy than its always-clamped control (13.35% versus 13.40%). We did not test significance for these accuracy differences.

## A worked example of removing subtraction

Take the signed local dot models at four passes. Freeze the model and its original calibration. Clamping the weights increased the centered target score by 0.01824 nats on average. The change in the distribution cost 0.00876 nats of forward KL, leaving a mean loss saving of 0.00948 nats. Thus removing subtraction after training helped on average, even though allowing it during training also helped.

A favorable centered shift occurred on 41.75% of token evaluations, and loss improved on 40.33%. The combined bound certified 25.00% of all evaluations. The tighter quadratic bound added 305,255 certificates to the 616,506 obtained from the symmetric bound alone. These are 3,686,400 token evaluations per cell, including 24 paired fits of the same 153,600 positions. They are not independent samples.

![Loss reversals and sufficient conditions](certificates.png)

## How to read this comparison

The [previous study](../full-causal/README.md) found a small, reproducible signed training benefit with short attention on PNNL reports. The same decision rule did not pass with full attention. We changed the source, initializations and shuffle orders, and measured the same model twice along one training trajectory. The [source audit](SOURCE.md) covers 1,024 distinct RFC abstracts, one 151-token window per work, and 153,600 next-token targets. Previous studies used later RFCs. No claim about forecasting future text follows from this split.

The two-layer decoders have three heads per layer and width 192. Plain models have 1,711,998 parameters and the two gated versions have six more. Local attention sees the current key and up to two previous keys in each layer. The total receptive field can extend further through stacked layers and input construction. Full attention sees every key in the causal prefix of the window. We compare dot and radial scorers under the same input construction and optimizer. Only the training rule differs between the two gated variants. Both use nonnegative weights for the primary evaluation.

Two passes process 9,830,400 targets. Four process 19,660,800. Every pass uses a fresh permutation of the same 32,768 windows. We restart the learning rate cycle and keep optimizer state. Repetition, optimization time and these restarts vary together. All checkpoints use the same temperature-fitting rule on a separate development set. Each perplexity exponentiates a mean token loss. It is not an average of per-model perplexities.

The [frozen plan](PLAN.md) requires positive adjusted lower bounds on loss and log rank, at least one millinat per token of mean loss saving, positive means on all four orders, and five of six common starts. Negative decisions reverse the signs. We bootstrap starts, orders and documents together in 50,000 paired product draws with two-sided Bonferroni intervals over 40 tests. To pass at a given window and budget, signed training must beat both controls with both scoring rules. A change in a decision alone cannot establish a difference in the two effects. The registered interaction tests that change directly. A deletion check removes one publication month or working group label at a time. Such checks cannot ensure independence between documents.

## What does the information diagnostic measure?

With one signed model and its original temperature fixed, switch to clamped inference. This differs from comparing two separately trained models. For each target we check that the loss saving equals the change in its logit relative to the old model's mean change, minus forward KL. If the centered movement exceeds an upper bound on KL, this certifies improvement. For logit changes spanning range d, we use the tighter of d tanh(d/4) and d²/8. The first bounds the sum of KL in both directions. The second bounds forward KL directly. See the [derivation](../layer-interventions/proof/TOKEN.md) and [interactive example](https://www.raulv.dev/KAM/token-gain.html).

Checks run per target with a numerical slack of 10⁻⁹. We retain per-document summaries and can recover aggregate event counts. Those summaries cannot identify which tokens were certified. An uncertified edit can still help. The certificates use realized logits and the target, so they are explanatory diagnostics and cannot choose edits before observing the answer. In the edits CSV, loss_change is clamped loss minus original loss. A negative number means improvement.

[Absolute scores](scores.csv) · [Intervals](tests.csv) · [Decisions](decision.log) · [Trajectory](curves.csv) · [Edit summaries](shift.csv) · [Group deletions](stability.csv) · [Verification](audit.log) · [Edit checks](shift-audit.log)

Aggregate results and code accompany this report. Exact replay requires the private data windows and archived model outputs.
