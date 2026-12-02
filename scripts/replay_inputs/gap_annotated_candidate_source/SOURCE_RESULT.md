# E188 · Author GAP source qualified for a separate annotated-candidate reader study

The source passed the prospective target of **96 development and 384 held snippets**, one per normalized Wikipedia title and balanced across source A/B gold slot and pronoun group. The source roles use the author’s publicly labeled validation and official test files at commit `83135f26025cdd705c04f77e940d0c9201116b80`. The native author development file stayed closed. The capture used 1,342,877 publisher bytes including metadata and verified exact original Git blob identities and publisher documentation and licence. [Author source and license](https://github.com/google-research-datasets/gap-coreference/tree/83135f26025cdd705c04f77e940d0c9201116b80)

| Stage | Development from validation | Held from official test |
| --- | ---: | ---: |
| Author snippets examined | 454 | 2,000 |
| Normalized source titles | 328 | 1,825 |
| Source geometry and row eligibility | 295 | 1,379 |
| One eligible row per title | 238 | 1,297 |
| Admitted blinded source map | 96 | 384 |

The independent audit verified that every original pronoun and candidate character offset reconstructs its original text. The primary qualification’s 77 developmental and 340 held `exact_offset` attritions are additional lexical-boundary requirements of this proposed assay. The native annotation offsets themselves were exact. There were zero cross-split normalized title matches, zero exact-span label conflicts, and four held rows from repeated normalized snippets were excluded. The earlier Wikipedia reservation and TabFact title metadata exclude 22 development rows and 50 held rows, covering 15 and 42 distinct titles respectively. These are matches under the frozen title normalization against 38,803 known union keys. Complete redirect/canonical page identities and uncovered prior title catalogs remain unresolved. [Aggregate source coverage](receipts/source-qualification.json) · [Independent verification](receipts/independent-source-readback.json)

All admitted rows provide exact marked candidate and pronoun spans, a lexical focus window and two matched non-mention geometry windows. Their maximum window distance difference was four lexical words per role. Character-width difference was at most three per role. The source pass establishes geometry and author label alignment. The two windows carry no human rationale, semantic-null or causal annotation. An inference-visible marked-candidate task differs from GAP’s official mention-detection task. A separate reader protocol should establish unmodified, mirrored A/B and selectable-window competence before any registered cue intervention. The blinded source map and separate scorer linkage are mode 0600 and reproduced byte for byte. No prompt, model inference or cluster action occurred in E188.
