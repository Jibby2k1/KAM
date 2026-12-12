# How far do short token counts get?

The primary five-token history model achieved perplexities of **26.486 on Web** and **35.697 on JOSS**. The minimum among the six prespecified depths occurred at two preceding tokens on both panels. That observation is descriptive. We fixed five as the primary depth before scoring and used no evaluation labels to fit weights.

| Preceding tokens | Web NLL | Web PPL | JOSS NLL | JOSS PPL |
|---:|---:|---:|---:|---:|
| 0 | 4.934433 | 138.994 | 5.144614 | 171.505 |
| 1 | 3.530398 | 34.138 | 3.711351 | 40.909 |
| 2 | 3.015732 | 20.404 | 3.260973 | 26.075 |
| 3 | 3.032174 | 20.742 | 3.317487 | 27.591 |
| 4 | 3.152679 | 23.399 | 3.458119 | 31.757 |
| **5** | **3.276611** | **26.486** | **3.575062** | **35.697** |

Each score averages natural log loss by token. Perplexity is its exponential. The 16,384 fitting windows supplied exactly 2,097,152 transitions, resetting at each row. Web has 98,304 predictions on 384 hosts. JOSS has 164,288 predictions on 227 dates. Both use only the final 64 next-token labels of each 129-token row. The earlier JOSS study covered 306,649 targets with longer context. Its published scores use a different denominator and evidence budget.

## Why the distinction matters

The [count law](COUNT_PLAN.md) interpolates the local frequency estimate with shorter histories using Witten–Bell weights, ending in a positive Jeffreys-smoothed unigram. Unseen histories fall through to the next shorter history. At depth two, the exact context and following label appeared together in training for 88.83% of Web and 84.22% of JOSS predictions. At depth five, these fractions fell to 25.80% and 20.89%. A long history can be specific yet have too few examples for a reliable estimate. These frequencies alone cannot determine why loss changed.

This deterministic baseline has a single training exposure and stores over four million distinct context–continuation pairs across orders. Work and storage differ from a neural decoder. The inputs are opened diagnostics. The experiment does not establish generalization to another publisher or the mechanism used by a learned network.
