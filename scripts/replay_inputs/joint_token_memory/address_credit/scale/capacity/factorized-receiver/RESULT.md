# Separate shortlist and token calibration transfer across two text sources

A 16-parameter receiver improves ordinary next-token prediction with the same frozen SmolLM2-135M, lexical cache, scoring head and shortlist. Eight parameters adjust the probability that the target lies in the selected vocabulary. The other eight adjust token probabilities within that vocabulary. Conditional probabilities outside the shortlist are preserved. The improvement clears the registered criterion against both the original global read and an archived wider lexical read on both sources.

## Held loss and perplexity

The held partition has 65,536 scored tokens from 512 unused FineWeb-Edu hosts and 12,288 from twelve 2026 Work and Pensions reports. The report role uses official licensed HTML bodies. The same-tokenizer overlap audit screened 979,972 candidate prefixes against 7,658,016 historical offsets over 15 earlier roles and found zero matches. This audit checks independence from the listed study tapes.

| Receiver | Web NLL | Web perplexity | Work and Pensions NLL | Work and Pensions perplexity |
|---|---:|---:|---:|---:|
| Full context | 2.682113 | 14.6159 | 2.404128 | 11.0688 |
| Wide lexical | 2.798872 | 16.4261 | 2.677813 | 14.5532 |
| Adaptive lexical | 2.802835 | 16.4913 | 2.712098 | 15.0608 |
| Frozen global | 2.798663 | 16.4227 | 2.696722 | 14.8310 |
| Membership only | 2.795852 | 16.3766 | 2.678296 | 14.5603 |
| Conditional token only | 2.793814 | 16.3432 | 2.681238 | 14.6032 |
| Combined | 2.791003 | 16.2974 | 2.662812 | 14.3366 |

The combined read gains **0.007661 [0.006222, 0.009154]** nats per token over frozen global on web and **0.033909 [0.025489, 0.043225]** on reports. It gains **0.007869 [0.005712, 0.009915]** and **0.015001 [0.004522, 0.024937]** over wide lexical. Intervals pair the three seeds and resample entire web hosts or report families. All three seeds improve against both baselines in each role. All four point estimates exceed the registered 0.003 minimum.

## What changed

The target belongs to the same shortlist on **48.09%** of web positions and **57.20%** of report positions in every receiver arm. The membership correction accounts for **0.002811** nats/token on web and **0.018426** on reports. The conditional correction accounts for **0.004850** and **0.015483**. They add exactly to the combined gain over global. The ranking correction has the larger web point estimate. On reports the paired interval for the difference between the two single corrections includes zero.

On archived validation, the shortlist event's ten-bin expected calibration error drops from 0.01627 to 0.00729. This is a description of the same validation data used for ridge selection. The held results above are the transfer test. Full-context prediction remains better by **0.108890** nats per token on web and **0.258684** on reports. This comparison improves a fixed receiver and does not establish a joint pretraining or general capability gain.

[Paired aggregate and all arms](summary.json) · [Archival calibration reliability](archival-calibration-check.json) · [Frozen decision](FACTOR_HELD.md) · [Source qualification](FACTOR_SOURCE.md)

## Worked gradient for the shortlist event

Let $b$ be the original probability that the true token is in the shortlist. Add a scalar $δ$ to the log odds. The new probability is $m=b e^δ/(1-b+b e^δ)$. With observed membership $y$ equal to zero or one, the gradient of the Bernoulli log loss with respect to $δ$ is exactly $m-y$. The original conditional token probabilities cancel out of this derivative.

For example, with $b=0.46$ and no shift, a hit gives gradient −0.54 and a miss gives +0.46. Gradient descent raises the odds after the hit and lowers them after the miss. A correction to token ranking inside the set acts through a separate conditional term. This is a scalar derivative with the selected set and conditional probabilities fixed. Joint training can still couple the two losses through the shared decoder and selector.

[Lean derivative proof](ShortlistOddsGradient.lean) · [Compiler and axiom audit](ShortlistOddsGradient.audit) · [Figure source](plot_shortlist_odds.py)

## Geometry of the outside odds

Take two outside tokens A and B, and group the remaining probability into a shortlist. The lexical distribution assigns probabilities (0.36, 0.24, 0.40) to the three categories. The other component assigns (0.10, 0.25, 0.65). Mixing with weight 0.25 on that component gives the common starting distribution (0.295, 0.2425, 0.4625), with A about 1.22 times as likely as B.

To raise shortlist probability to 0.60, the factorized receiver multiplies both outside probabilities by 0.40/0.5375. Their ratio stays at 1.22. Raising the global mixture weight to 0.80 achieves the same shortlist mass and gives outside probabilities 0.152 and 0.248. The ratio falls to 0.61 and B overtakes A.

In general, the comparison of odds at two gate weights can be cross-multiplied. The difference factors into the change in gate weight times the difference between the two endpoints' cross-products. Therefore a nonzero gate change preserves a given pair's odds exactly when the two endpoints agree on those odds. This is an inference-time result for a fixed decoder and shortlist. A separately trained decoder or a changed shortlist can alter the odds.

[Lean proof](ComplementOdds.lean) · [Compiler and axiom audit](ComplementOdds.audit) · [Illustration source](plot_complement_odds.py)
