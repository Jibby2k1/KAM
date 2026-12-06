# More correct retrieval with a frozen SmolLM2

Correct-address supervision lifted retrieval on two held text sources. Its next-token loss gains did not reach the prespecified threshold. The extra squared-coordinate term showed no resolved advantage over the cosine head.

All six arms use the same frozen SmolLM2-135M decoder, adaptive lexical cache and rank-48 input projection. Both scoring rules train 4,608 parameters. The arms cross cosine and cosine plus a squared-coordinate term with ordinary NLL, correct address labels, or within-age rotated labels. Each arm uses the same three paired seeds and has up to 1,048,576 target presentations. Checkpoints were selected by ordinary validation NLL before scoring. The 18 selections and 126 checkpoint hashes passed the independent seal.

## Held loss and recovery

Web contains 65,536 targets from 512 unused FineWeb-Edu hosts, with 29,341 eligible targets. Environment contains 8,192 targets from eight 2026 reports, with 3,012 eligible targets. Eligibility requires an earlier exact continuation token and a miss in the unchanged lexical shortlist. The exact overlap audit screened all candidate prefixes against 6,482,304 offsets in the historical same-tokenizer tapes.

Positive gains favor the first arm. Brackets show paired 95% intervals resampling the host or report and the seed. The primary criterion required a gain of at least 0.005 nats/token with an interval above zero on both sources.

| Contrast | Web NLL gain | Environment NLL gain | Web recovery gain | Environment recovery gain |
|---|---:|---:|---:|---:|
| Cosine correct vs NLL | 0.000473 [−0.000433, 0.001375] | −0.001996 [−0.004324, 0.000174] | +4.81 pp | +7.82 pp |
| Cosine correct vs rotated | 0.001602 [0.000822, 0.002381] | 0.001719 [−0.002217, 0.005782] | +3.29 pp | +3.43 pp |
| Product correct vs NLL | 0.000823 [−0.000207, 0.001793] | −0.002243 [−0.004575, −0.000243] | +4.70 pp | +6.83 pp |
| Product correct vs rotated | 0.001834 [0.000910, 0.002719] | 0.001814 [−0.000617, 0.004102] | +3.74 pp | +3.96 pp |
| Product correct vs cosine correct | 0.000123 [−0.000600, 0.000735] | −0.000600 [−0.002627, 0.001444] | −0.14 pp | −0.06 pp |

| Arm | Web perplexity | Environment perplexity |
|---|---:|---:|
| Frozen cropped | 17.1310 | 14.0735 |
| Frozen full context | 15.0181 | 10.5788 |
| Adaptive lexical | 16.7984 | 13.2261 |
| Wide lexical | 16.7212 | 12.9650 |
| Cosine NLL | 16.7526 | 13.0650 |
| Cosine correct | 16.7447 | 13.0911 |
| Cosine rotated | 16.7715 | 13.1136 |
| Product NLL | 16.7564 | 13.0696 |
| Product correct | 16.7426 | 13.0990 |
| Product rotated | 16.7733 | 13.1228 |

The full-context and wide lexical references have lower perplexity than all six learned heads on both sources. In Environment, the product-correct model finds the target more often than product-NLL, but its equal-mass correct-token removal has a smaller average likelihood effect, 0.02340 versus 0.02595 nats per target. The removal compares with an equal-mass move between non-target tokens and an exact restoration. Different models can retrieve and weight different examples, so the contrast needs a per-event decomposition to identify where the aggregate difference arises.

## Geometry of the learned addresses

The projection figure uses the leading directions of normalized **initialization** features from 64 validation hosts, then projects the learned query and key vectors on 64 other hosts. A second plane comes from 32 further hosts. Two dimensions capture 55.45% of initial squared norm in the main projection. Across six selected checkpoints and both planes, they preserve which side of the 48-dimensional dot retrieval boundary a query falls on only 64.17–65.04% of the time. Eight dimensions preserve it 75.60–77.03% of the time. This is the dot component in both heads, with the full nonlinear term excluded from this projection comparison.

Changing the basis under the product term, while holding the dot scores fixed, changes 13.33% of selected slots on eligible validation targets after training, averaged over three seeds and three prespecified orthogonal transforms. The corresponding initialization value is 13.88%. The selected-checkpoint change in NLL spans −0.00215 to +0.00137 nats/token across transforms and seeds. The cosine and signed-permutation controls preserve scores within numerical tolerance. The training result therefore gives no evidence that basis sensitivity itself emerged during learning.

A separate validation experiment nominates 4, 8, or 16 coordinates on 32 hosts and retains only their contributions on 64 disjoint hosts. The full product term finds three to five more correct tokens than the dot component alone among 3,586 eligible positions per seed. Every nominated sparse retained set finds fewer than dot alone. The tested nomination rule did not locate a small sufficient set.

[Held aggregate and paired intervals](summary.json) · [Validation learning curves data](validation-trajectories.json) · [Projection fidelity](address-projection.json) · [Basis and coordinate interventions](coordinate-summary.json) · [Fit and decision protocol](FIT.md)
