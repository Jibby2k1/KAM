# Does a model remember a training freedom we take away?

On 1,024 new Pacific Northwest National Laboratory report descriptions, allowing the model to subtract the current token during training improved predictions even after we removed that option at evaluation. At 1.71M and 5.19M parameters, perplexity fell by 0.48–0.69% relative to equally sized models trained with nonnegative weights. Both dot and radial attention also beat their plain local controls on loss and correct-token rank. The evidence supports a training effect shared across scorers. Whether it grows with width remains unresolved.

Consider the wider dot model. Training it with nonnegative weights gave perplexity 98.226. With the same parameter count, data, and nonnegative inference rule, allowing negative weights during training lowered perplexity to 97.545. The trained parameters carry the difference. This comparison cannot tell us which parameters matter, or whether another intervention would reach the same solution.

| Width | Scorer | Local PPL | Clamped throughout | Signed train, clamped test | Loss saving vs clamped [adjusted interval] |
|---|---|---:|---:|---:|---:|
| 192 | Dot | 125.979 | 125.859 | 125.032 | 6.592 [4.500, 9.333] |
| 192 | Radial | 125.669 | 125.548 | 124.948 | 4.791 [3.203, 6.629] |
| 384 | Dot | 98.229 | 98.226 | 97.545 | 6.948 [5.065, 9.183] |
| 384 | Radial | 97.984 | 97.976 | 97.454 | 5.342 [2.942, 7.324] |

Savings are millinats per target, positive for improvement. Perplexity exponentiates mean development-calibrated loss. The change in savings from doubling width was +0.357 [−3.128, 4.058] for dot and +0.551 [−2.068, 3.066] for radial. Neither interaction passed. The study did not register a radial versus dot superiority test. Eight L4 jobs completed 288 fits in 15,050 GPU seconds.

![Paired loss savings against both baselines](split.png)

## A visible change in learning

By the final update, negative current-token weights occurred in 44–46% of layer-two decisions in the wider signed models, versus 20–22% in layer one. The smaller models reached 27–28% and 8–9%, respectively. The larger change in routing frequency did not yield a clear increase in the training advantage.

![Training trajectories of negative current-token weights](timing.png)

## How much did removing subtraction change the predictions?

Freeze the signed model and its original temperature. Removing negative weights changed the most likely token on 4.8% of targets at width 192 and 6.8–7.2% at 384. For wide dot attention the average absolute loss change was 0.0817 nats, yet mean loss fell by just 0.00845. Improvements and regressions partly cancel. This inference switch is a different comparison from the training intervention above.

For a worked example, suppose the largest and smallest logit changes differ by one. Adding a constant to every logit cancels in softmax. Only the spread matters for this bound. The sum of forward and reverse KL is at most tanh(1/4), about 0.245 nats. Swapping the two logits (0.25, −0.25) attains the bound. In general a spread d gives an upper bound d tanh(d/4) ≤ d²/4. See the [derivation and Lean proof](proof/ENVELOPE.md).

The [post hoc check](bound_check.py) of the quadratic consequence passed on [98,304 document and fit averages](bound.log). Mean symmetric KL was 0.01257 versus a mean upper bound of 0.13843. This loose ceiling limits possible movement without predicting the sign of the loss change. These averages cannot check the sharp bound separately on each token.

## Design and interpretation

The [earlier study](../jacobian/README.md) found that signed forward values during training helped on World Bank working papers. Here we changed the text source, initialization seeds and batch orders. The [new panel](SOURCE.md) contains one centered 151-token window per Pacific Northwest National Laboratory report description. The 1,024 windows give 153,600 next-token targets. The screen found no exact 32-token matches with the reference corpora. That leaves possible overlap in shorter phrases or topics.

All models have two layers and three heads per layer. Each head can use the current position and two earlier positions. A learned gate can reduce the current token's effective weight below zero. The [clamp](../subtract/README.md) resets negative weights to zero and distributes the remaining weight over earlier tokens in their original proportions. We trained plain local attention and both gated variants using ordinary differentiation.

The score tables distinguish training and inference. SS-C means signed values and derivatives during training followed by clamped inference. CC-C means clamped throughout. Both compute the same branches with six scalar gates. Local denotes a decoder without the additional gates. A development-only temperature is fitted separately for each inference setting. Checkpoints illustrate learning. Only update 2,048 determines the registered results.

At width 192, each head has 64 coordinates and each gated model has 1,712,004 parameters. Width 384 doubles the head dimension to 128 and increases the count to 5,191,428. Counts include the flag embedding and exclude a training diagnostic probe. The plain model has six fewer parameters. Each fit sees 9,830,400 targets across two passes, or 5.74 and 1.89 training targets per gated parameter respectively. The embedding shift is fixed at 38 coordinates, so the fraction of the embedding shifted changes with width. Equal token budgets do not imply equal computation. Two widths at one token budget cannot establish a scaling law.

## How to read the tests

The [plan](PLAN.md) fixes six starts crossed with four orders per model. Resampling pairs models on those axes and on papers. Matching seed indices across widths does not give identical starting weights. We drew 50,000 paired bootstrap samples with Bonferroni adjustment over 20 tests. A positive comparison requires a saving of at least one millinat per token, positive adjusted lower bounds for both loss and correct-token log rank, favorable means in all orders and at least five common starts. The reverse rule tests for harm. The study requires wins over both clamped training and local attention in both architectures at both widths for an overall replication. Unresolved outcomes cannot establish equivalence. Dependence across papers from the same institution can limit generalization.

[Scores and perplexity](scores.csv) · [Registered tests](tests.csv) · [Decisions](decision.log) · [Paired cells](cells.csv) · [Month sensitivity](sensitivity.csv) · [Learning curves](curve.csv) · [Geometry](geometry.csv) · [Prediction changes](information.csv) · [Timing](timing.csv) · [Audit](audit.log)

The public release includes aggregate scores and code. Full replay needs private input windows and receipts.
