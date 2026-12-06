# Predictive utility transfers to two independent text cohorts

A frozen source-aware head trained on ordinary next-byte prediction cleared both registered native comparisons. It used the same count base, address bank, probability cap, and total distant mass as the unverified read. Only relative weights on distant records changed. The frozen query-only utility head lost slightly on both corpora. The edit-detection heads lost more.

Each cohort contains 32,768 byte targets with three paired fit repeats. The eight Gutenberg books have distinct authors. The eight Federal Register issues are dated across eight months of 2025 and preserve document-specific headings, citations and formatting within the extracted article text.

| Fresh cohort | Seven-byte count perplexity | Protected unverified perplexity | Protected utility perplexity | Utility nats saved vs unverified | Utility nats saved vs query only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gutenberg | 13.88355 | 9.88594 | **9.73927** | +0.01495 [0.01316, 0.01657] | +0.01580 [0.01389, 0.01754] |
| U.S. Federal Register | 10.57364 | 5.86186 | **5.82426** | +0.00644 [0.00548, 0.00731] | +0.00675 [0.00577, 0.00766] |

Perplexity is the exponential of mean byte NLL. Compare only byte-based evaluations with the same text preparation and target denominator. Intervals resample documents or issues with paired seeds preserved. The 0.15-nat pointwise budget holds across all protected arms and all six conditions.

## Shift and causal readout checks

| Cohort | Protected utility at +1 shift | Protected utility at +3 shift | Utility effect of same-dose correct-value removal on native |
| --- | ---: | ---: | ---: |
| Gutenberg | +0.00355 [0.00197, 0.00496] | +0.00320 [0.00179, 0.00462] | +0.24439 nats on 18,369 qualified bytes |
| U.S. Federal Register | −0.00436 [−0.00599, −0.00274] | −0.00537 [−0.00680, −0.00395] | +0.14020 nats on 17,024 qualified bytes |

Shift comparisons give signed nats saved per byte versus the protected unverified arm on the same shifted values. The loss increases under shifts on Federal Register and the clean benefit attenuates under shifts on books. In the matched removal test, changing wrong-value weights by the same dose leaves the raw observed-byte probability unchanged. The intervention checks that the model uses correct values at the frozen addresses. It does not imply that an authentic item is relevant, or that the artificial shifts reproduce natural corruption.

The native source-aware score directions for authenticity and predictive utility retain a negative centered cosine in all seeds. The ranges are −0.93 to −0.88 on books and −0.86 to −0.80 on Federal Register. On cases with observable source prefixes and both candidate types, this result can be compared with the within-query difference in target and rival scores in the aggregate. These are geometric observations about the readout, with no internal-circuit claim.

![Native and shifted transfer results for the two source-disjoint cohorts](../../../../../docs/demo/media/utility-transfer.png)

## Fidelity and scope

The published roster commits to book IDs and regular issue dates before held scoring. Title and author fields were checked against book headers, and each Federal Register issue date was checked against the official XML. The source audit covered 98,148 distinct candidate suffixes against 114,838,353 offsets across the pinned training, validation, test and earlier transfer tapes. It found no exact match at the audited length. The seal binds all three frozen utility coefficients, the earlier fit provenance, input digest, implementation and primary rule. The first HPG preparation job successfully made the audited tape and failed when it called the shared feature builder with the wrong argument shape. Only feature construction was retried. The seal, scoring and independent replay completed on HPG CPU, without GPU use. The replay reproduced the aggregate byte for byte.

The result supports transferable source-aware ranking in a frozen byte cache. Learning from scratch and broad language-model improvements still require matched pretraining and capability evaluations.

[Protocol](TRANSFER_PROTOCOL.md) · [Source roster](SOURCE_ROSTER.tsv) · [Exact overlap receipt](tape-receipt.json) · [Pre-score seal](TRANSFER_SEAL.json) · [Aggregate results](transfer-result.json) · [Slurm receipts](held-receipts.txt)

For reproduction, place the official files under `raw/` using the names `book-ID.txt` and `fr-YYYY-MM-DD.xml`. The issue URL pattern is `https://www.govinfo.gov/bulkdata/FR/YYYY/MM/FR-YYYY-MM-DD.xml`. Include the parent probability-floor study's `source/` directory on PYTHONPATH when running `prepare_sources.py` from this published checkout. The prep launcher uses the pinned earlier byte tapes, builds the overlap scanner, and generates the holdout feature receipt. The score launcher takes `seal`, then `score`, with the same paths. The feature-receipt JSON is embedded in the seal by digest.

[Byte-exact HPG replay digest](HPG-REPLAY.txt)
