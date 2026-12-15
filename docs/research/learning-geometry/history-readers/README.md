# Does the reader learn more than an average?

**Yes.** Given the same decoder and the same mean adjustment on training features, a reader that responds to prefix details beat an offset alone on both panels. Changing the way the reader learns these features helped on abstracts. The extra gain on books was unresolved.

![Four reader trajectories and held scores](trajectories.svg)

The first 128 updates tell a different story from the last. On books the raw reader saved 34.80 millinats per token against the decoder alone while ordinary centering saved only 16.70. Copying the raw reader's mean while learning centered slopes restored savings to 34.58. At 512 updates all three saved between 36.21 and 36.69. On abstracts the centered reader went from trailing by 10.15 to leading by 5.11. These early checkpoint comparisons are descriptive.

## At the fixed endpoint

Millinats saved per target, positive favors the first reader. Each of the six differences was positive in all 16 start averages. Passing required at least one millinat and a positive simultaneous lower bound with at least 13 positive starts on both panels.

| Comparison | Abstracts | Books | Both passed |
|---|---:|---:|---|
| Centered vs raw | 5.11 [3.56, 6.92] | 0.31 [−0.33, 1.03] | No |
| Matched mean vs raw | 5.09 [3.59, 6.84] | 0.48 [−0.14, 1.16] | No |
| Matched mean vs offset alone | 24.27 [19.84, 29.08] | 8.28 [6.17, 10.58] | Yes |

The raw reader already uses prefix information. Its improvement over the identical offset control follows by subtraction, 19.18 on abstracts and 7.81 on books. We cannot attribute all of the matched reader's benefit to token-specific cues. Prefix length and a difference in average adjustment on the evaluation set may also help. At fixed token positions, covariance between the matched reader's adjustment and the actual novelty indicator was positive on both panels, 0.02431 and 0.00685 respectively. This is an association.

## What the readers learn

Each reader starts at zero. It sees eight signals, including prefix length information through counts of distinct tokens, the repetition count of the current token and the fraction of first appearances over the last 4, 16 and 32 positions. It adds a single number to the log odds of a new token. This leaves the probabilities within each group unchanged. Direct recomputation checked the full vocabulary loss against the two-group calculation to better than 10⁻⁹ nats.

Take a feature vector x with training mean μ. The raw rule is a + w·x. Exactly the same function in centered coordinates is (a + w·μ) + w·(x−μ). We verified agreement throughout training to within 10⁻¹⁰. Training AdamW directly on centered features changes the gradients it receives. The raw slope gradient contains the centered gradient plus μ times the intercept gradient. This mixes the need to change the average prediction with the need to distinguish prefixes.

The matched reader copies the raw rule's training mean after every update while learning centered slopes. Its offset control copies the same mean and has zero slopes. Matching the training mean allows the average shift on a different corpus to differ. We also ran moving minibatch centering and an independently fitted offset.

Each reader follows the same evolving detached decoder for 512 updates. We replayed 16 starts crossed with dot and radial queries and hard and smoothed objectives. The 128 abstracts and 256 book windows each contain 150 targets and were already examined in earlier studies. The primary checkpoint was fixed at 512. Intervals cross starts with windows in 50,000 paired resamples, Bonferroni adjusted over six comparisons. A second calculation used only the binary losses and reproduced the intervals and decisions.

The 25 L4 allocations used 1,444 GPU seconds. These readers observed changing decoder predictions without feeding gradients back. The result does not establish that replacing a reader improves decoder training.

[Gradient derivation and Lean checks](mechanism/README.md) · [Endpoint tests](gates.csv) · [Scores by setting and checkpoint](summary.csv) · [512-step traces](curves.csv) · [Plot data](curves.json) · [Plot code](trajectory_plot.py)

In the score file H and S indicate hard and smoothed targets. The pairing column is 1,000 times the within-position covariance. In the traces, slope norm uses ordinary Euclidean coordinates and depends on feature units.
