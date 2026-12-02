# Source qualification for SciDocs citation relevance

The screen uses the BEIR publisher test judgments at one pinned immutable revision. It searches for two judged query papers whose relevant citations overlap and whose exclusive relevant sets contain at least two papers on each side. It keeps held publication roles unchanged and measures how often candidate pairs share positive citation graph components.

| Restriction | Constructive or exact pair count | Both exclusive sets have at least two keys |
| --- | ---: | ---: |
| Query disjoint, with a shared positive citation | 257 | 257 |
| At most one pair per positive citation component, with a shared positive | **53 exact maximum** | **53** |

The registered 200-pair and 60-strong-pair floors both fail under the component-disjoint restriction. One citation component connects 552 of the 1,000 judged query papers and carries 215 pairs of the query-disjoint construction. Treating those pairs as independent would change the unit of analysis. The screen ends at annotation-level capacity. The full text corpus, the exact common candidate bank and earlier-use title lineage were not opened. These relevance judgments concern citation relationships between papers. Their unit differs from question-conditioned sentence evidence in MASH-QA.

The first bounded capture refused an unexpected quoted validator. Two metadata-only traces confirmed the same-origin cache route and exact pinned validator. The revised capture preserves the original object, size cap, checksums and census. [Exact census](receipts/capacity.safe.json) · [Capture receipt](receipts/capture.safe.json) · [Original capture stop](receipts/original-stop.safe.json) · [Generated replay and correction](E507_SOURCE.tar.gz) · [Publisher data](https://huggingface.co/datasets/BeIR/scidocs-qrels)
