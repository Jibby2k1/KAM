# NatConfQA independent source feasibility

**Decision. The Climate-FEVER lane misses the 72-family floor.** The published release contains 57 original Climate-FEVER conflict topics. Grouping by source claim, question and displayed passages reduces these to 16 components. Two components support the strongest mechanical check. The study required 24 families each for development, calibration and held assessment. No role was assigned, and no model output or human semantic judgment entered the census. [Aggregate receipt](census.safe.json) · [Authors' methods and data](https://arxiv.org/html/2508.12355v1)

| Source check | Questions | Author conflict topics | Exact components | WH questions |
|---|---:|---:|---:|---:|
| Climate-FEVER release conflicts | 182 | 57 | 16 | 57 |
| Exactly two distinct answers with a published conflict link | 161 | 57 | 16 | 36 |
| Stable answer-to-passage mapping under the numbering rule | 46 | 17 | 8 | 10 |
| At least one linked exclusive passage for each answer | 35 | 13 | 6 | 9 |
| Also a normalized verbatim linked quotation for each answer in its exclusive passage | 7 | 3 | 2 | 2 |
| Also disjoint linked passage sets and an additional unlinked passage | 4 | 2 | 2 | 1 |

The released file contains 855 questions, including 178 neutral questions alongside the 269 conflict and 408 support questions. The census uses all 601 Climate-FEVER rows to build the graph before eligibility, including neutral and support rows. The HealthVer lane is outside the census. The 57 original Climate-FEVER conflict claims match the publisher sidecar by claim ID and exact claim, evidence and WH question strings. Five sidecar paragraph collections differ from the finalized release's embedded source collections. The census always uses finalized displayed paragraphs. [Immutable v1.0 release](https://github.com/EN555/ContraQA/blob/71864ed8d3913b879e9032755458cd411084c6b5/data/v1.0/ContraQA.json) · [Immutable original annotations](https://github.com/EN555/ContraQA/blob/71864ed8d3913b879e9032755458cd411084c6b5/raw_data/healthver_climate-fever_conflcits_with_questions_and_answers.json)

The author loader preserves numeric answer evidence references from annotation fields. The bound coordinates allow zero-based and one-based interpretations in different rows. Some rows require both conventions to index their values, which no uniform basis can satisfy. The census tries both uniform conventions within each question. It counts a mapping only when at least one is in range and all in-range interpretations give the same normalized paragraph sets and verbatim-quotation sets for both answers. In the exact two-answer pool, **19** questions have no legal uniform basis and **96** have two legal interpretations whose passage geometry differs. Another **27** admit zero-based indexing only, **15** admit one-based indexing only, and **4** admit both with the same result. A unique convention by range is a mechanical check. Human evidence and answer adjudication remain separate. [Author loader and indexing](https://github.com/EN555/ContraQA/blob/71864ed8d3913b879e9032755458cd411084c6b5/src/contraqa/dataset_loader.py#L119-L149)

The graph joins exact release topic IDs and underlying claim IDs plus normalized claim text, question text, every displayed paragraph, and every annotated evidence quotation. Normalization uses NFKC, casefolding and whitespace collapse, preserving punctuation and word order. All 601 Climate-FEVER rows yield 65 components, the largest with 329 questions. The release has no stable article ID per displayed paragraph. Redirects, paraphrases, nonoverlapping excerpts from one article, earlier KAM corpora, and checkpoint pretraining exposure can further reduce independence. No linked passage was inferred from model behavior. An unlinked passage is a candidate control and may contain usable evidence. These counts give mechanical ceilings for this test. [Census implementation](census.py)

## Custody and replay

The authors state a CC BY 4.0 release intention for NatConfQA and report that the two predecessor datasets carry no explicit license. Their Climate-FEVER passages trace to Wikipedia. The declared benchmark terms apply to the authors' release contributions, and underlying passage reuse remains subject to source attribution and applicable original text terms. The pinned repository has no separate license grant specifying redistribution of each upstream passage. This package therefore publishes code, counts and immutable file commitments. Keep the original files in private storage and use the links to obtain them from the publisher. [Authors' licensing and source provenance](https://arxiv.org/html/2508.12355v1#A1) · [Wikipedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)

```sh
python3 -B census.py \
  --publisher-release "$OWNER_CONTRAQA_JSON" \
  --original-conflicts "$OWNER_ORIGINAL_CONFLICTS_JSON" \
  --output "$FRESH_COUNT_RECEIPT"
cmp census.safe.json "$FRESH_COUNT_RECEIPT"
```

The program validates the exact size, Git blob SHA-1 and SHA-256 of both inputs before parsing and requires a new aggregate output path. Raw source text, passage identifiers, questions, answers and per-question traces are absent from the receipt.
