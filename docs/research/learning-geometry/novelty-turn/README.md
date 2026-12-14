# When did the model learn which tokens repeat?

Imagine reading “the cat sat on the …”. Before predicting a specific word, ask a simpler question. Will the next token be one that already appeared? A small helper learns to shift the odds of a **new** token. Almost all of its initial output is a constant. If we remove what it can predict from position alone, is the remaining signal useful?

![The history correction across four checkpoints](paths.png)

**The sign changed between two observed checkpoints.** In each of 64 joint fits and 64 detached controls, the centered contribution hurt at 128 updates and helped at 256, 384 and 512 on both opened panels. These are 16 paired starts crossed with two queries, two training objectives and two gradient settings. They share data. The book advantage at 256 for joint training was small and uncertain, +0.44 [−0.09, +0.98] millinats per target.

## What did the helper learn?

The helper adds one number to the logits of tokens absent from the prefix. In joint training (R), the corrected loss also updates the decoder. In the detached control (B), the helper learns from detached logits while the decoder receives its ordinary loss. Both have access to the same nine statistics, including how often the current token has appeared, how many distinct tokens have appeared and novelty over the last 4, 16 and 32 positions.

At 128 updates the constant component accounted for 98.91% of the joint helper’s mean squared output on abstracts. At 512 it still accounted for 94.38%. Position explained another 1.41% and variation between prefixes at the same position explained 4.21%. This small component carried useful information. A single number summarizing overall output size would miss the reversal.

## How much confidence transferred?

We evaluated the helper alone on top of a position-based novelty predictor. Positive numbers mean lower binary log loss in millinats per target. All rows use the same abstract-based position predictor. Each window has 150 targets.

| Final helper | 128 abstract windows | 256 book windows |
|---|---:|---:|
| Joint, original strength | +14.32 | +2.27 |
| Joint, strength fitted on separate abstracts | +31.79 | −9.49 |
| Detached, original strength | +15.60 | +3.10 |
| Detached, strength fitted on separate abstracts | +36.04 | −7.78 |
| Logistic regression directly fit on the nine features | +45.29 | +1.25 |

Scaling the joint helper saved an additional 17.47 millinats on abstracts but cost 11.76 [9.66, 13.82] on books. The nonnegative fitted multiplier averaged 3.64 at the end. At the first checkpoint it was zero for every fit. Permitting a negative multiplier then saved 20.15 on abstracts and 9.50 on books. These are exploratory readouts. They do not measure full next-token perplexity or establish an advantage for either attention rule.

## Worked derivation

At a fixed position let y be one for a new token and zero otherwise. Let z be the common log odds and u the centered contribution from a particular prefix. Binary log loss is

    L(y,z) = log(1 + exp(z)) − yz.

Swap the two contributions u and v between examples with labels a and b. Compare swapped loss to original loss. The two log-normalizers cancel, leaving

    L(a,z+v) + L(b,z+u) − L(a,z+u) − L(b,z+v) = (a−b)(u−v).

Averaging over all ordered pairs and dividing by two gives the population covariance of labels and contributions within that position. This is exactly the expected loss increase from a uniform random reassignment, including possible self-matches. It measures useful pairing independently of a common offset. [Three Lean statements](Pairing.lean) check the exchange, sum and centering identities. [Axiom audit](Pairing.log) uses Lean 4.23.0 with Mathlib and warnings as errors.

On books, the joint pairing term moved from −1.77 at 128 updates to +1.99 at 256. Of that +3.76 change, +2.59 came from the feature indicating the current token was new and +1.04 from the four-position novelty rate. This allocation depends on the chosen correlated features. It does not identify a unique internal circuit.

At 512, the book pairing term was +4.34. A mismatch of position means contributed −0.29 and the convexity cost was 1.78, leaving +2.27. Increasing the scale multiplies the pairing benefit linearly while the convexity cost grows nonlinearly. That explains how the same useful pairing can worsen prediction.

## Scope and checks

This reuses the [shared-scale training receipts](../shared-scale/README.md). The first 128 shuffled abstract windows set the per-position probability (new count + 0.5)/129, per-position feature means and scalar fits. We used bisection on [0,64] or [−64,64]. The direct logistic control minimizes summed binary loss plus half the squared coefficient norm. No book refit. Dot and radial queries and hard and transition-smoothed objectives have equal weight. [Aggregate data](summary.csv) include 20,000 paired resamples of starts and windows, pointwise 95% intervals conditional on calibration, and no correction for exploration. Windows from a common source may remain dependent. Two numerical implementations agreed on held abstract gains to 0.00003 millinats. A separate covariance calculation reconstructed the linear terms. [Regenerate the chart](plot.py) with NumPy and Matplotlib.

The stream changed at the 128-update boundary. These checkpoints alone cannot separate time, training data and optimizer history. The same sign pattern under detached training limits any claim specific to feedback into the decoder. Both evaluation panels were examined in previous studies.
