# A covariance scorer learns generated unseen lengths with fewer labeled examples

Both registered criteria passed. Across unseen lengths of 8, 12 and 16 clauses, the average covariance advantage over the first three label budgets was **+17.88 percentage points [17.54, 18.22]**, positive in **all 12 paired fits**. At the last budget it was **+7.21 [6.87, 7.55] points**, exceeding the registered −2-point noninferiority bound. The intervals are simultaneous paired family-bootstrap intervals conditional on the fixed fits and latent directions. [Prospective protocol](PROTOCOL.md) · [Aggregate with fit, length and gap counts](clause-length-transfer.safe.json)

| Distinct labels per fit | Seen lengths, covariance | Seen lengths, self-attention | Unseen lengths, covariance | Unseen lengths, self-attention |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 67.01% | 51.45% | 65.99% | 51.38% |
| 512 | 89.53% | 63.10% | 87.83% | 62.74% |
| 2,048 | 99.92% | 91.37% | 99.85% | 85.90% |
| 8,192 | 99.99% | 97.03% | 99.97% | 92.76% |

## What the comparison establishes

The candidates contain the same entity and predicate features. Only their correspondence changes. The scorer with explicit centered pair products uses that correspondence directly. The learned contextual comparator receives both raw clause vectors at each token and can combine them with a residual SiLU block and full self-attention. Its mean over clauses has the same length scaling. Both branches start at the identical stock function and receive the same ordered labels and updates. The two branches have 270 trainables but differ in the number and form of their effective features, initialization and operation counts. The label generator deliberately uses one rank-one covariance interaction. The result establishes an advantage for this inductive bias under the specified generated family, optimizer, noise and length shift. Both arms can improve further outside the measured label budget. The study provides no evidence about real-document transfer or superiority over a fitted direct matrix or alternative contextual control. [Effective-matcher diagnostic protocol](EFFECTIVE_MATCHER_PROTOCOL.md)

The strict unit is one candidate pair with both input clause relabelings correct, stock included and ties taken as failures. Seen and unseen roles each contain **36,864** families across fixed fits, with 1,024 families per length in each fit. The outcome file measures strict pair ranking. The prospective wording that also mentions attention selection has no corresponding registered selection statistic or run output. No token shortlist is evaluated in this generated comparison.

## Reproduction

The two independent CPU runs use 12 paired seeds and 96 saved weights each. Their fit locks and every checkpoint match byte for byte before held evaluation. The fit-lock SHA-256 is `725d5665117e30a0f23258bdf70d198af8488064b4bef61aded430ae1d805705`. The held aggregates also match byte for byte at `8fff17d12eac174410dc2c1ab9fcbcd0f6f5d1553511ddb55b12149466706c51`. The locked runner digest is `3c0eb6c8a3f80568eb5420c6ab188d8516ea56bc81f462c71a927df258a65110`. The generated fixture checks matched parameter counts, masking, relabeling, exact pair identities, bootstrap reconstruction and a damaged fit lock. [Runner](run_generated.py) · [Fixture](fixture_generated.py) · [Course figure](../../../docs/demo/media/clause-length-transfer.pdf)
