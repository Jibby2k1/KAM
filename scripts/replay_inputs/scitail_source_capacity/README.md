# E283 SciTail native premise-pair source audit

**Internal source capacity passes narrowly.** SciTail v1.1 has 25 qualifying test-only exact source components and 31 strict matched premise pairs within them. The registered threshold was 24 components. Only 10 test-only components and 12 strict pairs remain under the conservative check that excludes every component with publisher-marked SciQ ancestry. The audit therefore supports an internally separated SciTail panel and leaves a 24-component panel independent of prior SciQ work unqualified. Exact comparison with prior OpenBookQA and SciQ cohorts requires their approved native projections.

| Official role | Complete native rows | Strict pairs before role isolation | Role-exclusive strict components | Role-exclusive strict pairs | Role-exclusive non-SciQ components | Role-exclusive non-SciQ pairs |
|---|---:|---:|---:|---:|---:|---:|
| Train | 23,596 | 602 | 350 | 522 | 33 | 54 |
| Development | 1,304 | 22 | 10 | 13 | 6 | 8 |
| Test | 2,126 | 43 | 25 | 31 | 10 | 12 |

A strict pair fixes the publisher's normalized hypothesis and uses one distinct originally retrieved entailment premise and one distinct neutral premise. Premise word-token counts must be exactly equal. Each premise must also fall in the same 0.2-wide Jaccard bucket for lexical overlap with the hypothesis. Requiring the same unique original question and answer identity leaves all strict counts unchanged. The published claim is derived from a question and its known answer. These pairs measure relative support for that supplied claim and the release's neutral judgment. The task covers single-premise discrimination and supplies no compositional or counterfactual labels. There was no model inference or estimate of model quality. [Official AAAI paper](https://cdn.aaai.org/ojs/12022/12022-13-15550-1-2-20201228.pdf)

The full exact graph links role rows on every normalized question, hypothesis or retrieved premise in one text namespace, including cross-column matches. It has 1,478 connected components. The largest has 193 rows and 553 test rows lie in mixed-role components. The test and train roles share 137 exact premise strings, one hypothesis and two source questions. The narrower question/hypothesis-only diagnostic retains 36 qualifying test-only components. All source rows entered the graph before duplicated or ambiguous pairs could be excluded. The publisher marks 1,255 of 2,126 test rows as SciQ-origin and 871 as other source families. Fifteen of the 25 independent strict test components contain SciQ-origin records. Exact row-level overlap with the earlier SciQ cohort remains unassessed.

## Source, representation and license

The pinned publisher ZIP is 14,174,621 bytes with SHA-256 `3fccd37350a94ca280b75998568df85fc2fc62843a3198d644fcbf858e6943d5`. CRC checks passed for the ZIP and the checksum agrees with the historical file commitment in the publisher's dataset metadata. The archive is named SciTail v1.1 even though its included role filenames use the v1.0 naming convention. [AllenAI data page](https://allenai.org/data/scitail), [Ai2-hosted v1.1 ZIP](https://ai2-public-datasets.s3.amazonaws.com/scitail/SciTailV1.1.zip), [AllenAI historical dataset metadata and checksum](https://huggingface.co/datasets/allenai/scitail/blob/aab6dc1266af9909436e999d469d737166005626/dataset_infos.json)

The archive-specific BigBIO data card lists Apache-2.0, consistent with the publisher's companion repository license. The official ZIP includes citation and format documentation. It has no separate license file, and the AllenAI historical dataset metadata leaves its license field blank. The source ZIP is owner-only and omitted from the replay bundle. [Archive-specific BigBIO data card](https://proceedings.neurips.cc/paper_files/paper/2022/file/a583d2197eafc4afdd41f5b8765555c5-Supplemental-Datasets_and_Benchmarks.pdf#page=45), [AllenAI repository license](https://github.com/allenai/scitail/blob/main/LICENSE)

Canonical TSV preserves all 27,026 official role rows. SNLI-format counts agree after mapping its entailment label name. The richer predictor format omits nine training rows, although it agrees for every covered question and answer during the exact join. The official annotation ledger resolves source provenance for all 27,026 role rows. All plausible source question texts were included when an exact premise-hypothesis-label key appeared with more than one original question. There are 50 such training rows, none in development, and 10 in test. The ledger's source category identifies a corpus and published partition. The enumerated fields carry no unique native question ID. The aggregate JSON commits every consulted role file and the annotation ledger.

## Replaying the audit

Obtain the pinned publisher source separately. Run the following commands with Python 3.9 or newer.

```sh
chmod 600 SciTailV1.1.zip
python3 -B -m unittest -v test_source_audit_e283
python3 -B source_audit_e283.py --archive SciTailV1.1.zip --output fresh-aggregate.json
cmp aggregate-e283.json fresh-aggregate.json
python3 -B verify_capacity_e283.py SciTailV1.1.zip aggregate-e283.json
```

The audit builds source families using breadth-first traversal and counts matches within disjoint length/overlap bins. The independent verifier uses union-find on the role files and a bipartite augmenting-path algorithm on each hypothesis, and confirms the internal and non-SciQ capacity results. Five generated tests passed and aggregate replay was byte-identical. This package contains counts, commitments and code. The frozen protocol and schema addendum are included.
