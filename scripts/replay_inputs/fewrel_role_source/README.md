# Natural role-binding source qualification on FewRel

FewRel supplies Wikipedia relation examples with human-reviewed directed labels and annotated endpoint spans. Use the authors' exact training file and relation metadata at commit `278a2315d2138810a379cd8d5718914dc56e2582`. The dataset authors distribute the corpus under CC BY-SA 4.0. Both full blobs match the author's pinned Git object hashes. The official validation and hidden test are excluded from this experiment. All public artifacts are counts or hashes. [Authors' license and splits](https://thunlp.github.io/1/fewrel1.html) · [FewRel paper](https://aclanthology.org/D18-1514/)

Freeze 21 directed properties in five broad families. Ten properties occur among the 64 author training relations. Of 7,000 instances for those ten properties, **6,697** have two distinct single contiguous mentions that match the source strings and are unique in the sentence under the registered normalization. Form opposite mention-order pairs inside each property. Keep entity IDs and exact sentence fingerprints disjoint across all selected source rows. This is a deterministic greedy witness of feasible capacity.

| Relation family | Present properties | Matched opposite-order pairs | Matched pairs under equal mention lengths | Clears registered family floor |
| --- | ---: | ---: | ---: | --- |
| Creation | 2 | 472 | 146 | yes |
| Institution | 2 | 352 | 128 | yes |
| Place | 5 | 318 | 130 | yes |
| Kinship | 1 | 311 | 171 | no |
| Birth and death | 0 | 0 | 0 | no |
| Total | 10 | 1,453 | 575 | 3 families |

The three qualifying families furnish **1,142 matched source pairs**, or **404** in the separate equal-width selection. The kinship family has one eligible property and remains a secondary source. Each selection excludes duplicate entities and exact sentence reuse. Article IDs are absent and neither near duplicates nor provenance across articles are verified. An annotated directed relation supplies its endpoint roles. The controlled reversal of the reader request changes the requested role without asserting a negative world fact. No model predictions were computed in this source census. [Frozen criteria and commitments](protocol.json) · [Aggregate results](../../../results/general_benchmarks_evidence_loss/ld05-fewrel-role-source.json)

To replay, fetch the two author files using the pinned URLs in `source-members.jsonl`, copy this package's protocol and source receipts into a separate scratch directory, and pass that directory to `python3.11 -B audit.py "$working_input" "$new_aggregate"`. It verifies the exact Git blob and SHA-256 identities before parsing. Keep downloaded source bodies and any derived case-level material outside the public repository.
