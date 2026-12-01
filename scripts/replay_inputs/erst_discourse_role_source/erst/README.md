# eRST source qualification for discourse span roles

The author training roster contained 47 distinct documents in four explicitly licensed genres. The pinned native eRST files totalled 2,095,038 bytes. The fixed relation inventory contained 694 primary edges. A total of 329 had eligible exact single-unit endpoints under the native tree rules. The joint gate selected 12 pairs across three semantic relations and 24 distinct documents. Each pair matches the semantic relation and source genre while reversing the native order of the queried role. Source documents and exact normalized endpoint wording are globally disjoint in this witness.

| Semantic role | All eligible role-first / role-second edges | Registered joint pairs | Role-first / role-second edges without attached marker |
| --- | ---: | ---: | ---: |
| Cause | 61 / 54 | 4 | 15 / 18 |
| Condition | 52 / 17 | 4 | 3 / 3 |
| Evidence | 11 / 134 | 4 | 6 / 127 |

The exact maximum joint capacity is 21 same-genre pairs over 42 articles, with 10 cause, six condition and five evidence pairs in that assembly. Optimizing families independently gives ceilings of 16, 11 and eight pairs respectively. Those witnesses can reuse articles across families and their capacities cannot be added. The source pool cannot meet the 4-per-family gate without publisher-attached discourse markers. The condition family has at most three opposite-order pairs in that subset. The marker status comes from the positive token-coordinate signal metadata on the primary edge. A missing signal does not establish that the span lacks surface cues.

The endpoints are elementary discourse units. The normalized cause label combines native `causal-cause` and `causal-result` by applying their opposite documented satellite and nucleus meanings. Condition and supporting evidence use the annotated satellite. The nucleus uses a direct segment or a uniquely resolved native nuclear segment, so this audit does not rate complete discourse arguments covering multi-unit spans. The article is the independent unit. Duplicate exact strings are checked and shared authorship can still occur. This material is source feasibility for discourse roles. The independently scoped MuLMS and FewRel studies concern named-entity roles. No model was fit or scored. The publisher development, test and second test documents remained sealed. [eRST annotations and methodology](https://aclanthology.org/2025.cl-1.3/), [authors' role definitions](https://wiki.gucorpling.org/en/gum/rst), [pinned corpus release](https://github.com/amir-zeldes/gum/tree/1d999e5a0327ecb83015007774f6a9be23ecbc41), [source license and attribution](https://gucorpling.org/gum/citations.html).

## Reproduce

Use Python 3.11, NumPy 2.4.6 and SciPy 1.17.1. The source lock step accesses only the author’s license, split declaration and Git metadata. The fetch step writes the 47 declared native training members to local private storage. The aggregate is row-free. Share the aggregate and code together with the citations and keep downloaded texts separate.

```sh
python -B fetch_pinned_train.py lock private
python -B fetch_pinned_train.py fetch private
python -B audit.py --self-test
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -B audit.py --private private --out private/replay.json
cmp aggregate.json private/replay.json
```

SHA-256 commitments

```text
protocol.json          538c87218e61327547a9d02793bde0988f94a3771ee604c0c53f50697908a515
fetch_pinned_train.py  af33d5b2212bab9880de97a89198b03ab83c26f20b6455e9917143aebba1e66a
audit.py               608c8b59736ac3270d34d81e409702773e2d7638c10e4eaa81be5a5ccc25233b
aggregate.json         b81268a0e4c87f443d4c6cfd7d7e0fc6d1e59296463ae88d7d56c9ea4355b790
```
