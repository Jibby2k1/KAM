# Does AdamW erase the difference?

AdamW momentum reduced the directional gap between two candidate updates by 82% on the ordinary path and 84% on the reflected path. Their absolute separation grew slightly on both paths. The optimizer made the arrows point in more similar directions while preserving a measurable difference in where they ended.

![Illustration of the effect of a common translation](history.png)

## What we measured

Each first-layer key projection received two candidate updates from the same batch and starting model. The candidates differ by whether the gradient includes the direct derivative of the key length penalty. We measured them at the states reached during ordinary and reflected training. Directional gap means one minus cosine. The reductions above compare the mean gaps immediately before and after adding inherited momentum. They are percentages of cosine loss, not of degrees or prediction error.

![Optimizer stages](optimizer.png)

| Last 512 steps | Full training | Reflected training |
|---|---:|---:|
| Directional gap at clipped gradients | 0.23975 | 0.51314 |
| After adaptive scaling | 0.27834 | 0.50353 |
| After adding momentum | 0.04961 | 0.08191 |
| After weight decay | 0.04962 | 0.08201 |
| Relative distance before → after momentum | 0.748 → 0.315 | 1.005 → 0.404 |
| Absolute RMS distance before → after momentum | 0.000808 → 0.000811 | 0.001104 → 0.001113 |

The angular result survives all six registered tests. From clipped gradient to complete AdamW step the gap fell by 0.190 [0.127, 0.232] and 0.431 [0.404, 0.470]. Adding momentum at fixed candidate denominators reduced it by 0.229 [0.212, 0.245] and 0.422 [0.403, 0.443]. Each contrast was positive in nine starts. Reflection still left an extra 0.032 [0.018, 0.043] in eight of nine starts. The difference between paths shrank by 0.241 [0.188, 0.310], positive in all nine.

The absolute distances increased by about 0.4% and 0.8% respectively, descriptive comparisons without an equivalence test. No step reached the clipping threshold. Including finite-precision subtraction changed each mean final directional gap by less than 0.000001. These one-step measurements cannot tell whether many small differences accumulate, cancel or change token probabilities.

All 18 training archives replayed exactly. The largest relative projection error was below 0.000001. The predicted first-layer key weights after the observed AdamW update matched the optimizer at every one of 36,864 steps. An independent script verified 756 stage rows and all six decisions. Eight jobs consumed 834 L4 seconds.

## Why an angle can be misleading

Two gradients point right and up, (1, 0) and (0, 1). They differ by 90° and their tips are √2 apart. Add the same (10, 10) to each. The new vectors (11, 10) and (10, 11) differ by about 5.45°. Their tips are still √2 apart.

This matters for AdamW. Each candidate update combines the new gradient with an inherited first moment, scales coordinates by an adaptive denominator and adds weight decay. At a common denominator, inherited momentum translates both candidates together. If the two denominators differ, even shared history can change their separation. Common weight decay cancels from the absolute difference in exact arithmetic. [Formal derivation and Lean proof](proof/README.md)

## What we held fixed

We replayed the [first-layer geometry study](../gradient-turns/README.md) under full and reflected training. For each batch the same model state produced two candidate key-weight gradients, one omitting the direct derivative of the length penalty and one including it. The reflected path flips a component during actual training. Both diagnostic candidates are evaluated before reflection. All other parameters, the actual clipping coefficient and incoming AdamW history are fixed within a pair.

| Stage | Calculation |
|---|---|
| G | Raw gradients at the first key projection matrix |
| C | Apply the same observed global clipping multiplier |
| V | Scale the current contribution using candidate-specific second moments and learning rate |
| H | Auxiliary check using the same denominator from the actual update for both candidates |
| M | Add first-moment history to V before division |
| W | Include decoupled weight decay |
| F | Measure the step by subtracting the proposed finite-precision parameter from the original |

We used the original learning rate schedule, β₁ = 0.9, β₂ = 0.95, ε = 10⁻⁸ and weight decay 0.01. For each start, concatenate the two candidate sequences separately over updates 1537 through 2048. The directional gap is one minus their cosine. Relative distance divides the distance between them by the root mean square of their lengths. Absolute distance is the root mean square of the per-step Frobenius distances between the candidate matrices. A common clipping multiplier preserves a single step's angle but can reweight a pooled measurement.

The [registered tests](PLAN.md) resample nine paired starts with replacement 200,000 times. Each comparison requires at least eight signs in agreement and a Bonferroni-adjusted interval excluding zero across six tests. The data order stays fixed. These local interventions leave alternative histories, biases, other layers and downstream predictions untested.

[Stages](stages.csv) · [Paired tests](tests.csv) · [Check errors](checks.csv) · [Independent replay audit](verify.log) · [Numerical implementation](step.py)

Plotting requires only the table. Full replay requires the original inputs and receipts, excluded from this aggregate release.
