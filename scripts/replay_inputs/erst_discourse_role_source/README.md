# Directed relation source metadata preflight

## SemEval-2018 Task 7

The organizers' clean training partition contains 350 abstracts with manually marked mention spans and semantic relations. At exact author repository revision `8225743e41a180424fc59a9ba4ffffcdffd5ec6a`, the two independently addressable training members sum to 514,879 bytes.

| Training member | Bytes | Git blob |
| --- | ---: | --- |
| `1.1.text.xml` | 471,113 | `4a831f67316b79073aa6312f4c09a2ed8fffeaee` |
| `1.1.relations.txt` | 43,766 | `faf824f8cafd7fe94c74bfc02c1b6ca47444bfa8` |

The organizer repository declares no project license in repository metadata and has no license object in the pinned tree. The organizer's CodaLab terms cover result submissions and invoke test-data licensing without granting terms for the training annotations. The publication traces the abstract text to earlier corpora derived from the ACL Anthology Reference Corpus, which has separate underlying-text terms. The organizer materials examined did not establish permission for the final enriched training annotation release. The span schema uses a span identifier with no attached entity type. A publisher-grounded equal-entity-type test would also require a valid typed join that covers the enriched release. The preflight stopped at metadata. Training and evaluation bodies remained unopened. [Organizer training repository at the audited revision](https://github.com/gkata/SemEval2018Task7/tree/8225743e41a180424fc59a9ba4ffffcdffd5ec6a), [organizer proceedings article](https://aclanthology.org/S18-1111/), [organizer competition terms](https://competitions.codalab.org/competitions/17422), [underlying ACL Reference Corpus terms](https://catalog.ldc.upenn.edu/products/LDC2009T29), [ACL Anthology material scope](https://aclanthology.org/faq/copyright/).

## Licensed alternative for discourse roles

Georgetown GUM v12.2.0 at `1d999e5a0327ecb83015007774f6a9be23ecbc41` has 211 unique official training documents in the author split manifest. The following prospective subset consists of 47 documents across four genres whose underlying text is explicitly documented as CC BY by the authors. The native eRST annotations are CC BY 4.0. The paths can be filtered by exact document ID using the authoritative split manifest before any data request. The 47 source IDs are disjoint from development, test, and second test IDs. Each has exactly one native `.rs4` and one optional token-alignment `.xml` object in the pinned Git tree.

| Source genre | Training docs | Native eRST `.rs4` bytes | Optional `.xml` bytes |
| --- | ---: | ---: | ---: |
| Academic | 14 | 484,748 | 510,170 |
| Conversation | 11 | 600,219 | 525,477 |
| Textbook | 11 | 472,075 | 483,372 |
| Creative Commons vlog | 11 | 537,996 | 477,767 |
| **Total** | **47** | **2,095,038** | **1,996,786** |

The manifest is `splits.md`, Git blob `6273af04cc384c1de4173cc41bff6cd251ee4161`, 7,378 bytes. The four named genres are sufficient for a bounded source census. The document-level split and one article per role row give at most 23 independent opposite-order pairs before relation and geometry filters. This metadata does not establish balanced role capacity. No underlying document or annotation body was fetched. [Pinned GUM version](https://github.com/amir-zeldes/gum/tree/1d999e5a0327ecb83015007774f6a9be23ecbc41), [pinned split metadata](https://github.com/amir-zeldes/gum/blob/1d999e5a0327ecb83015007774f6a9be23ecbc41/splits.md), [pinned annotation license](https://github.com/amir-zeldes/gum/blob/1d999e5a0327ecb83015007774f6a9be23ecbc41/LICENSE.md), [author source licensing and attribution](https://gucorpling.org/gum/citations.html).

A prospective source-only audit should use a common endpoint kind, two exact single elementary discourse units, and define gold semantic roles independently of whether the annotated attachment points from satellite to nucleus. For example, combine `causal-cause` and `causal-result` while preserving cause versus result, and keep `contingency-condition` and `explanation-evidence` as separate labels. Prefer the direct annotated edge between two contiguous single units over structural descendants or produced chain links. Check both native text orders within each semantic relation with a shared source-document roster and exclude exact bodies repeated under distinct names. Distinguish token-verified evidence with explicit discourse markers from cases in which published signals lack such a marker. Binding clause roles in discourse is a separate estimand from binding roles for named entities in scientific papers. [eRST documented relation semantics](https://wiki.gucorpling.org/en/gum/rst), [authors' eRST article](https://aclanthology.org/2025.cl-1.3/).

The alternative GDTB annotation has an exact training `.rels` object (`rst/disrpt/eng.pdtb.gum_train.rels`, 9,088,182 bytes, blob `78505ce77382540601c0aa4953c32d1f6159cc17`). Its authors describe some machine-selected training relation senses and inferred connectives. A human-authored eRST role experiment should retain those layers as a distinct potential sensitivity. [Authors' GDTB methods](https://aclanthology.org/2024.emnlp-main.684/), [pinned source format documentation](https://github.com/amir-zeldes/gum/blob/1d999e5a0327ecb83015007774f6a9be23ecbc41/rst/gdtb/README.md).
