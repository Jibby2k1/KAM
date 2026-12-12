# Exact short counts beat both dot decoders within the storage cap

The two-token history model preserves the original depth-two predictions with 309,921 bytes to spare. We chose this history length after seeing the prior sweep on these same panels. The result establishes feasibility on two opened diagnostics. It does not estimate performance on a new source.

![Loss versus stored bytes](rate.png)

| Predictor | Bytes per fit | Web NLL | Web PPL | JOSS NLL | JOSS PPL |
|---|---:|---:|---:|---:|---:|
| Unconditional | 16,724 | 4.934433 | 138.994 | 5.144614 | 171.505 |
| One token | 364,786 | 3.530398 | 34.138 | 3.711351 | 40.909 |
| Two tokens, minimum 16 | 473,676 | 3.897576 | 49.283 | 4.129846 | 62.168 |
| Minimum 8 | 574,906 | 3.592081 | 36.310 | 3.841923 | 46.615 |
| Minimum 4 | 763,616 | 3.315116 | 27.526 | 3.585611 | 36.075 |
| Minimum 2 | 1,172,516 | 3.118091 | 22.603 | 3.384599 | 29.506 |
| **Exact two tokens** | **2,214,231** | **3.015732** | **20.404** | **3.260973** | **26.075** |
| Original two tokens | unconstrained | 3.015732 | 20.404 | 3.260973 | 26.075 |
| Original five tokens | unconstrained | 3.276611 | 26.486 | 3.575062 | 35.697 |
| Dot N/B | 2,524,152 | 3.770930 | 43.420 | 3.980262 | 53.531 |
| Dot J/M | 2,524,152 | 3.576156 | 35.736 | 3.734400 | 41.863 |

Each fit used 2,097,152 transitions within 16,384 rows. We scored labels 65 through 128 (zero based) on 98,304 Web and 164,288 JOSS targets. N/B means standard training and bare scoring. J/M trains and scores through a mixture with a causal prefix reader. We averaged step-512 token losses over eight fits and exponentiated mean loss for perplexity. Each network stands alone.

## Paired differences

| Neural loss minus exact counts, nats per token | Web | JOSS |
|---|---:|---:|
| N/B | 0.7552 [0.7320, 0.7787] | 0.7193 [0.6996, 0.7386] |
| J/M | 0.5604 [0.5303, 0.5897] | 0.4734 [0.4450, 0.5016] |

All eight seeds favored counts in each comparison. All four lower bounds exceeded the prespecified 0.001 threshold. Intervals use 24,000 paired bootstrap draws, resampling whole hosts (384) or papers (227, one per selected date) and independently resampling seeds. Both methods use the same sampled groups and actual token denominator. Counts have no seed variation. Percentiles 0.625 and 99.375 target approximate 95% family coverage across four comparisons, conditional on the fit tape and chosen design. The plotted individual intervals and other comparisons are nominal 95%. See [aggregate scores](aggregate.json) for all contrasts.

## Why it fits

With vocabulary 2,046, even a triple has fewer than 2³³ possible keys. Encode the history and label in base 2,046 with order given by the section. Store 33 key bits and seven count bits together. Zero signals an additional 32-bit count. All counts fit because none exceeds the total transitions. The three sections have 1,976, 67,666 and 368,989 nonzero entries. Including the versioned header, the entire file costs 20 + 5 × 438,631 + 4 × 5,264 = 2,214,231 bytes (17,713,848 bits). The neural allowance is 631,038 × 32 = 20,193,216 bits.

The unconditional probability is (count + ½)/(total + 1,023). For each history let n sum retained counts and T count its distinct retained labels. Use (label count + T × suffix probability)/(n + T) when n is positive and the suffix alone otherwise. Summing the numerator gives n + T. Positivity follows from the unigram. Exact integer recovery therefore preserves every probability by induction. The reloaded model reproduced all archived depth-two window and group loss sums exactly. No fit tape or cached lookup is needed for scoring.

Pruning applies only to triples. Dropping singletons cost 0.1024 [0.0965, 0.1083] nats on Web and 0.1236 [0.1192, 0.1281] on JOSS. Even the one-token control beat J/M on point estimates. Aggressive pruning at 16 did worse than that control on both panels. For a discarded outcome in a retained context the suffix probability is multiplied by T/(n + T), at most 1/17 at this cutoff. This penalty helps explain the risk of pruning. It does not isolate the cause of the measured change.

This is a persistent-state comparison. Both sides exclude the same tokenizer and language representation, generic runtime, algorithm code, current prefix and temporary work. The count inference source adds 1,581 bytes if charged separately. Its reconstructed arrays alone occupy 8,673,136 bytes, and the full CPU scoring process peaked at 65,470,464 bytes in the replay. No RAM, speed, optimized neural compression, retrieval mechanism or universal superiority claim follows.

## Checking the calculation

[Protocol](PROTOCOL.md) · [Encoding](fit.py) · [Model reader](model.py) · [Scoring](score.py) · [Reduction](reduce.py) · [Byte totals](sizes.json) · [Neural comparison](../responsibility/README.md)

The included scripts document the estimation procedure. The original fitting and scoring inputs are private. The [aggregate verifier](../verify.py) checks the storage calculation and matches the loss values to the independent neural and count studies.
