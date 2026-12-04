# The clause-pair product helps early and contextual SiLU catches up

On generated test families with doubled irrelevant cue noise, the explicit product reaches **98.25%** strict accuracy after 32 updates, versus **96.11%** for the matched contextual SiLU branch. At update 256, accuracy is **99.77%** and **99.98%**, respectively. The paired product-minus-SiLU difference is **−0.20 percentage points [−0.32, −0.09]** at that registered endpoint. The explicit branch misses the practical gate. [Frozen protocol](PROTOCOL.md) · [Aggregate receipt](clause-pair-generated.safe.json)

![Generated in-distribution and shifted clause-pair accuracy error curves, showing the early product gain and the final contextual SiLU result](../../../docs/demo/media/clause-pair-generated.png)

| Shifted held endpoint at update 256 | Strict families, of 24,576 | Accuracy |
| --- | ---: | ---: |
| Clause-pair product | 24,520 | 99.77% |
| Equally sized contextual square | 24,520 | 99.77% |
| Equally sized contextual SiLU | 24,570 | 99.98% |
| Fixed product with partners swapped inside the learned branch | 55 | 0.22% |

The product exceeds its fixed-weight partner-swap control by **99.55 points [99.43, 99.66]**. The swap reverses the learned pair term and keeps the stock score and original target fixed. That verifies dependence on the pairing in the generated mechanism. It is not an independently trained competing reader. Both primary intervals are simultaneous over 20,000 family resamples within the 12 fixed fits. The SiLU comparison favors the product in one fit. The partner-swapped comparison favors the original in all 12.

Product and square have identical strict counts in every fit at every measured age. When the two candidates differ only by one partner exchange, square polarization and product give proportional pair-margin features. The fixed RMS calibration cancels that proportionality under tied parameters. This is an exact equivalence control. The early product lead over SiLU is descriptive. At update 64, SiLU already has a slightly smaller shifted error count. All three learners reach **100%** in distribution by update 64. The result identifies a structured early-learning advantage on this generator and no final accuracy benefit at the registered effect size. A variable-clause-count comparison with matched exposure is a distinct test of that learning hypothesis. [Checked covariance and marginal-pooling example](../../../docs/research/ClausePairCovariance.lean)

The 144 fitted checkpoint files were verified before either held role was generated. An independent full CPU fit and held replay with a different Python hash seed produced byte-identical fit lock `e8de249963c77d3b6c598bd2bde59d8861701ebffdde0e85682381999192e7b3` and safe aggregate `78f6b93e6dc54a3ea1327f58b5f61e22e405b8bbfb85a060c31427a0b01ee1b1`. [Experiment runner](run_generated.py) · [Vector figure](../../../docs/demo/media/clause-pair-generated.pdf)
