# Matched Llama readers on QuaRTz development

The standard result supplies the author's qualitative rule, situated question and original A/B options for all **384** development questions. The seven frozen Llama readers use the same prompt, candidate token boundary and model family. A reader selects the higher of the ` A` and ` B` logits. The untouched reference uses one checkpoint. The fitted architecture rows average three paired seeds. [Prespecified design](PROSPECTIVE_E334.md) · [Verified source and grouping](../quartz_verified_source/README.md) · [Original benchmark](https://aclanthology.org/D19-1608/)

| Rule and question supplied | Untouched Llama | KAM | Dot |
| --- | ---: | ---: | ---: |
| Original A/B order | **82.03%** | 79.95% | 75.78% |
| Swapped option order | 80.99% | 79.86% | 74.65% |
| Average the two aligned margins | 83.59% | 83.07% | **83.68%** |
| Each option order independently correct | 75.26% | 72.40% | 57.20% |
| Original-order conditional two-choice NLL | 0.412 | **0.394** | 0.461 |

KAM's original-order lead over dot is **+4.17 percentage points [1.29, 7.12]**. The paired checkpoint deltas are +5.47, +2.86 and +4.17 points. The primary interval resamples all rows within each of 41 publisher-parent groups and holds the three checkpoint pairs fixed. The three-seed crossed sensitivity is [1.02, 7.52] points. Untouched Llama has the highest original-order accuracy. The pooled KAM–dot point difference is −0.61 points. The rate of getting both presentations independently right differs by +15.19 points. These two secondary scores measure different behavior under choice order.

## Withholding fields

| Fields visible in original order | Untouched Llama | KAM | Dot |
| --- | ---: | ---: | ---: |
| Question and options | 74.22% | 73.00% | 67.01% |
| Rule and options | 50.00% | 50.00% | 49.74% |
| Options only | 49.74% | 49.74% | 50.00% |

Adding the rule to the question raises original-order accuracy by **7.81** points for untouched Llama, **6.94** for KAM and **8.77** for dot. The KAM–dot difference in that increment is **−1.82 points** and is negative in each pair. These prompt deletions change the number and positions of tokens. Differences concern visibility in the evaluated prompt. Full-view deterministic lexical controls score 47.92%–50.00% with the same denominator. The class census is exactly 192 A and 192 B. Conditional NLL divides only over the two stipulated tokens.

## Replay and scope

All seven RTX PRO 6000 jobs in HPG array **53803930** sealed 3,072 two-logit records each before any key value was read. Each model passed generated BF16, causal, position and timing gates, with occupancy at widths 64 and 128. The owner-side scorer verifies all seven terminals, both source hashes, native author order and exact option identity before opening the 384 development answer keys. Two fresh scorer runs yield the same [safe aggregate](aggregate.safe.json), SHA-256 `33411c79a7a08ca72720734050f11b99ddf80ecea65af6cea0952bb9ffc7ce8e`. The primary and secondary author-choice mappings also agree with an independently implemented identity check. Timing describes batches on the stated GPU and does not measure a serving path. The official test file remains unopened. The exact-clean and verified native-flip comparisons remain withheld.

The public [runner](read_e334.py), [grader](grade_e334.py) and [generated scorer fixture](fixture_grade_e334.py) retain the registered mechanics. Native prompt tokens, item titles, individual outcomes and answer keys remain in owner custody.

The [exact deployed source and generated reader fixture](E334_READER_CODE.tar.gz) are retained together to preserve the HPG stage manifest byte for byte.

An [exploratory exact decomposition](../quartz_choice_order_diagnostic/README.md) accounts for the pooled and both-orders difference using both recorded margins and the original tie policy.
