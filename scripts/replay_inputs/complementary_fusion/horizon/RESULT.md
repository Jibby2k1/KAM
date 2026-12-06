# Opening the same targets to a longer history

A frozen SmolLM2 complementary cache continues to gain when its causal search horizon grows from 1,024 to 8,192 tokens without changing the 16 recent and eight older address slots. On 16,384 exact matched targets, fusion perplexity falls from 10.546 to 9.615. Full-context SmolLM2 remains better at every horizon.

| Accessible context | Cropped decoder PPL | Adaptive lexical PPL | Dot and lexical PPL | Full-context PPL |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 12.076 | 11.054 | 10.546 | 8.722 |
| 4,096 | 12.076 | 10.549 | 9.961 | 7.487 |
| 8,192 | 12.076 | 10.282 | 9.615 | 7.042 |

At 8,192, fusion saves 0.09246 [0.06243, 0.12811] nats/token over its 1,024 horizon, and 0.06712 [0.05602, 0.08078] over adaptive lexical at the same 8,192-token horizon. Intervals resample eight issues and three paired readout seeds. The 8K dot shortlist contains a correct value older than 1K on 48.08% of all targets. On 10.96% of all positions it contains a correct value older than 1K while lexical has no correct value. The target token IDs and 256-position decoder's scored log probabilities are bitwise identical at every horizon. Candidate features and key states can change with the longer observed prefixes. This is a matched-target comparison of full retrieval horizons.

These windows come from eight issues also used in the prior transfer study. Exact target-prefix auditing excludes repeated scored prefixes from the earlier tapes. The result measures length tolerance on the same source documents. It leaves document transfer and serving latency outside its scope.

With a retained correct mass A and total W, adding mass a with correct share c changes the retained fraction to (A + ac)/(W + a). The difference has the sign of c − A/W when the masses are positive. If all added mass is wrong, the correct fraction goes down. The finite [Lean proof](HorizonEvidenceMass.lean) checks this identity and preservation of its ordering at a fixed positive write. A real top-k change can also drop earlier candidates, and the fitted gate can vary, so the identity alone does not determine the observed likelihood changes.

## Aggregate replay

Preparation job 54410129 froze the paired target panel. GPU retry 54410878 finished all three widths outside Bala after initial jobs stopped on a missing NumPy import before scores were saved. The archive contains group totals, the target clock hashes and cropped log probabilities. It contains no raw documents or tokenized target tapes.

```sh
mkdir replay
tar -xzf horizon-receipts.tar.gz -C replay
python summarize.py replay replay/summary.json
cmp replay/summary.json horizon-summary.json
python plot.py replay/summary.json replay/frozen-horizon.png
```
