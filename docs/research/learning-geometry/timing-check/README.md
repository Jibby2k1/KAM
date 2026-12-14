# A short-lived improvement from delayed fitting

The [two-pass result](../rank-shift/README.md) suggested a simple correction. Train an extra readout after the base has finished a pass, so the readout can see the model it will be used with. We tested this idea again after four passes. It failed the main comparison against the base on scientific abstracts.

![Four-pass savings by source](four.png)

## Four passes

All arms saw the same 512 batches of 32 windows with 150 targets each. Online fitting trains alongside the changing base. Final-only fitting copies the online head and its optimizer after three passes and replays the last pass with the finished base. The third arm waits at every pass and fits on that checkpoint. All three receive the same number of head updates. The extra forward passes cost computation.

On abstracts, delaying only the last pass saved 1.46 [0.72, 2.28] millinats per target against online for dot and 1.41 [0.74, 2.14] for radial. It lost 18.67 and 19.65 against the base. Delaying every pass hurt more. Selecting an edit strength between zero and two on the first two training batches of the final pass increased the final-only costs to 39.74 and 40.92. Training examples were a poor guide to the scale on this panel.

[Perplexity, accuracy, reciprocal rank, Brier score and loss](four.csv) · [Adjusted tests](four-tests.csv) · [Chart](plot.py)

## What mattered in the earlier result?

![Pass-two controls](training.png)

During pass-two readout training we independently changed which checkpoint supplied the score vector in the objective and which supplied the hidden states feeding the extra layer. Every readout was then evaluated with the second checkpoint. The later scores with earlier states saved 5.67 [2.46, 8.83] for dot and 5.52 [2.12, 8.96] for radial over the base. Earlier scores with later states cost 150.42 and 151.74. These unusual combinations expose sensitivity to mismatched inputs. They cannot show that improving hidden states is inherently harmful.

[All training combinations](cross.csv) · [Tests](cross-tests.csv) · [Chart](cross.py)

## Does the base need to see the same examples immediately beforehand?

Starting after pass one, split the next 128 batches in half. Give the base the first half. Train a readout against that frozen base on either the first or second half. Now reverse the halves, repeating from the original first checkpoint. Average these two comparisons per start and evaluation window. The branch-specific base always supplies the reference loss. This is a shorter, 192-update comparison.

| Savings on abstracts in millinats per target | Dot | Radial |
|---|---:|---:|
| Same half vs base | +4.28 [0.87, 7.69] | +3.62 [−0.08, 7.27] |
| Opposite half vs base | +10.02 [6.12, 13.91] | +9.35 [5.14, 13.51] |
| Opposite vs same | +5.74 [4.94, 6.59] | +5.73 [4.87, 6.58] |

All 16 starts favored the opposite half in both models. That arm also beat the online comparison. On books it still increased loss. The halves have distinct windows, but 3,072 of the 4,096 windows had appeared in pass one. Using the other half also expands the pool of distinct recent examples seen by the combined system. No conclusion follows about examples never seen before.

[Scores by branch](half.csv) · [Adjusted tests](half-tests.csv)

### Why reverse the halves?

A single comparison can favor a particular half simply because its examples suit the readout. With equal weight in both directions, additive effects of which half trained the base and which trained the readout cancel exactly. The remaining interaction can reflect several mechanisms, including exposure to a wider set of recent examples. [Worked example and eight Lean results](paired.md).

## Why compare the second and fourth passes?

By the fourth pass, three things have changed. The base has trained longer, the readout starts from a different set of weights and Adam moments, and its learning rate is lower. To isolate these effects, fit all eight combinations on the exact same second-pass batches. Use the checkpoint under study for both fitting and evaluating each head. A separate fourth-pass run restores the actual order of those same training windows. This gives a direct check against both original endpoints.

For each factor, measure the change in saving when switching that factor from its early to its late setting. Average over the six orders in which the factors can be changed. These contributions sum to the change at fixed batch order. Add the observed order difference at the late endpoint to recover the total change. This convention shares interactions between the factors. The contribution of the base includes the change in the predictions we evaluate against.

![Change in savings over the two extra passes](factors.png)

| Contribution in millinats per target | Dot | Radial |
|---|---:|---:|
| Base checkpoint | −17.30 | −17.52 |
| Readout weights and optimizer history | +1.72 | +1.47 |
| Learning-rate schedule | −7.62 | −7.57 |
| Batch order at the late endpoint | −0.001 | −0.004 |

The later base accounted for the largest loss of benefit. The smaller late learning rates also hurt on average. Keeping the later head history helped slightly. Batch order was unresolved. Every tested combination using the later base had negative mean savings on abstracts, even with the earlier learning rates. These are effects on the usefulness of the extra layer. They do not measure deterioration of the underlying model.

In [the eight combinations](budget.csv) each bit after gain selects the early (0) or late (1) setting for base, history and rate respectively. Native4 uses the fourth-pass batch order. [Adjusted tests](budget-tests.csv) · [Plot](factors.py)

## Scope and checks

These four studies used previously examined panels, each with 256 windows of 150 targets. Only scientific abstracts were primary. For each experiment, we resampled the 16 paired starts and evaluation windows independently 100,000 times. The two-sided percentile tails were 0.025 divided by the family size. Each directional decision also required 13 consistent starts and the same sign after deleting any single evaluation window.

The training checkpoint comparison had 12 tests, the four-pass comparison 10, the split replay 10 and the budget comparison 8. These separate adjustments do not cover the entire research history. Each study ran 32 L4 jobs including controls, consuming 733, 1,073, 757 and 1,268 GPU seconds respectively. The last study reproduced both original endpoints. CSV losses and savings are in nats. Reciprocal rank uses one plus the number of strictly higher scores as the rank. Wire, bill, books and articles denote Reuters, BillSum, books and scientific abstracts.
