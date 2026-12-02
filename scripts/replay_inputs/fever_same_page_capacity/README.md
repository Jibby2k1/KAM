# FEVER same-page evidence capacity

The complete labeled shared-task development release contains **19,998** author claims. The census preserves each minimal native evidence alternative after removing duplicates and redundant strict supersets. It keeps alternatives separate when counting this annotation-level ceiling. [Official task release](https://fever.ai/dataset/fever.html) · [Pinned publisher deposit](https://zenodo.org/records/4925954)

| Annotation requirement | Exact page IDs | Provisional page-link components |
| --- | ---: | ---: |
| Ordinary same-page reversal | 940 | 834 |
| Same author verdict | 934 | 829 |
| Ordinary reversal valid for all alternatives | 593 | 548 |
| Two exclusive evidence sentences on both sides | 0 | 0 |

The ordinary floor is 200 exact pages. The strong floor is 60. No pages meet the strong requirement, so the study stops before opening the Wikipedia archive or measuring retrieval. The 940 ordinary pages are an optimistic annotation-only count. Independence from earlier Wikipedia carriers and the original claim-generation page remain unverified.

The deposited JSONL adds a `verifiable` field to the four-field format description. All 19,998 rows have the same five-field schema, and the flag agrees with the verdict everywhere. The last replay changes only that wire admission check and preserves the original evidence rules. The source archives include the two transport refusals, an exact metadata diagnosis of a repeated identical media header, and the accepted checksum-bound acquisition and schema adapter. [Exact source and counts](receipts/annotation-census.safe.json) · [Transport receipt](receipts/transport.safe.json) · [Independent header metadata](receipts/header-only.safe.json)
