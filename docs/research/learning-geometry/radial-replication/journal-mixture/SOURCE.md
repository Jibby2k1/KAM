# A joint replication panel of journal abstracts

The panel contains 1,024 distinct works first published from January through March 2025. A local [Europe PMC](https://europepmc.org/) archive provided 18 API pages. All retained records have open-access status, a CC BY license label, a DOI, PubMed ID, matching journal ISSN and recorded bylines. Only the visible abstract text entered tokenization.

| Journal | Works |
|---|---:|
| Plants | 389 |
| Polymers | 308 |
| Behavioral Sciences | 156 |
| Nanomaterials | 114 |
| BMC Plant Biology | 33 |
| BMC Psychology | 24 |

We froze eligibility before extracting windows from 2,159 previously screened abstracts. The original collection favored long abstracts that could supply a 1,280-byte passage and had stopped before scoring because two venues were too small for that study. The present pooled sample spans 90 publication dates and 18 journal-month combinations. Its three monthly counts are 347, 336 and 341.

Records were ordered by SHA-256 of the string 50947 followed by a colon and lowercase DOI. We required distinct work identifiers, normalized titles and text digests. No two selected papers share a normalized author name or recorded ORCID. The rule also required at least 550 characters and 64 different five-word sequences, with at most 30% of these sequences present among previously accepted abstracts. The first 1,194 records yielded the panel after excluding 162 for byline overlap, seven for token overlap with reference texts and one for repeated token sequences.

The frozen 2,046-ID tokenizer reproduced every abstract byte for byte. Each sample uses 151 contiguous tokens at the midpoint, rounding the start down. This gives 150 next-token targets per paper and 153,600 overall. A second pass reconstructed every window and verified all 122,880 contiguous 32-token sequences were unique. None matched any of 27,255,445 reference sequences across training, development and earlier corpora, including PNNL, World Bank, RFC and two other journal collections.

These are new works for the decoder comparison. Biomedical prose was represented in training. The overlap checks cannot rule out shared topics, shorter excerpts, paraphrases or authors publishing under different names. Two journals supply about 68% of the panel. Interpret pooled results in light of this composition. Publication dates do not establish prospective forecasting.
