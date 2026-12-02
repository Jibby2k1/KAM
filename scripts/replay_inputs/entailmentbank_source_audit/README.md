# E281 EntailmentBank source-only audit

**Decision. Stop for an independent held panel.** The publisher's Task 2 test split has 77 rows with two distinct gold premises in one explicit inference and at least two distinct, explicitly marked nongold distractors. Once rows sharing any exact displayed context sentence are connected, all 1,840 train, development and test rows fall in one component. This leaves zero qualifying test-exclusive components against the prospectively frozen minimum of 24. All official roles and rows were preserved.

| Task 2 measure | Train | Development | Test |
|---|---:|---:|---:|
| Public role rows with proofs and named distractors | 1,313 | 187 | 340 |
| Structurally valid rooted proofs | 1,311 | 187 | 337 |
| Distinct two-premise single-step rows with two distinct distractors | 269 | 41 | 77 |
| Distinct two-leaf multistep rows with two distinct distractors | 1 | 0 | 1 |

Task 1 publishes the same role counts, complete used leaf-set counts and proof topology counts without distractors. Its strict one-step row counts are 269, 41 and 77. Task 3 publishes the same role counts with blank proof fields, so the audit records no native Task 3 topology. Same-role multisets of publisher ID, normalized question and normalized hypothesis match for all 1,840 rows across the three tasks. Their task variants supply correlated views of the same source material.

| Cumulative exact Task 2 linkage | Components | Largest component | Cross-role test rows | Qualifying test-only components |
|---|---:|---:|---:|---:|
| Publisher ID, exact question, hypothesis or whole used leaf set | 1,749 | 8 | 21 | 66 |
| Add an edge for any shared used gold fact | 412 | 1,246 | 273 | 28 |
| Add an edge for any shared displayed fact, including distractors | 1 | 1,840 | 340 | 0 |

The train and test roles share 1 exact question, 13 exact hypotheses, 13 entire used gold leaf sets, 453 individual used gold facts and 2,803 displayed context facts. Train and test have zero shared publisher IDs. Context text was verified against the publisher's sentence mapping for all nine role files. Text equality used Unicode NFKC, casefold and whitespace collapse, retaining punctuation, numerals and word order. The overlap partition retained reachable gold leaves even when a proof contained an orphan clause or repeated premise. The strict candidate screen excluded those proofs. Across Task 2, there are five excluded topology rows and 45 differences between the declared depth and depth computed as the longest root-to-leaf inference path among valid proofs. Declared inference-step counts agree for all 1,835 structurally valid Task 2 rows. Full histograms and pairwise intersections are in [the aggregate](aggregate-e281.json).

A structural deletion removes one premise needed by the published inference. A same-task substitution uses an explicitly named, distinct publisher distractor. The release supplies no intervention-level label establishing that the remaining context lacks another proof, or that a changed claim is false. A semantic counterfactual or necessary-evidence claim would need its own blinded qualification. The hypotheses already incorporate the question and its correct answer, so the eligible task measures proof composition for a supplied claim. The evidence of exact overlap is internal to this release, and exact comparison to prior OpenBookQA and SciQ projections remains unassessed. This audit supports no model or geometry outcome. [Original EMNLP paper](https://aclanthology.org/2021.emnlp-main.585/)

## Source and license

The [AllenAI repository](https://github.com/allenai/entailment_bank) links the [publisher download page](https://allenai.org/data/entailmentbank), which routes to the [public release index](https://drive.google.com/drive/folders/1YjjeZy9FEbXh-84-HjqOu8Rfve9oj1Te). Its [May 2022 v3 folder](https://drive.google.com/drive/folders/1SmnCw-Dfad3a68AmZZtG4jBz6UUKFkZk) contains the [exact official ZIP](https://drive.google.com/file/d/1kVr-YsUVFisceiIklvpWEe0kHNSIFtNh/view). Its SHA-256 is `fe05a02f181bb3d27fa2f8bafda824f7a988af9df59f848d694458925be7c497` (7,821,348 bytes). ZIP CRC checks passed and an independent published v3 MD5 agrees. [Independent checksum](https://github.com/princeton-nlp/nlproofs#entailmentbank)

Archive-specific license remains unverified. The publisher-linked Drive listing and ZIP carried no license notice, and a scan of text extracted from all 686 pages of the authors' readable release found no license statement. The evaluation repository carries Apache-2.0. Third-party dataset metadata reports conflicting CC BY 4.0 and CC BY-SA 4.0 terms. After public acquisition for private source and license verification, only aggregate counts and replay code were retained in the portable handoff. The original ZIP and book are owner-only and excluded from the handoff. [Evaluation repository license](https://github.com/allenai/entailment_bank/blob/main/LICENSE), [authors' readable release](https://cognitiveai.org/dist/entailmentbank-book-may2022.pdf), [third-party CC BY report](https://zenodo.org/records/8155593/files/Dataset-licenses.pdf), [third-party CC BY-SA report](https://huggingface.co/datasets/nguyen-brat/entailment_bank/blame/main/dataset_infos.json)

## Replay

Obtain the pinned official ZIP separately. Give it owner-only permissions and then run Python 3.9 or newer from this directory.

```sh
chmod 600 release-v3.zip
python3 -B -m unittest -v test_source_audit_e281
python3 -B source_audit_e281.py --archive release-v3.zip --output aggregate-replay-e281.json
cmp aggregate-e281.json aggregate-replay-e281.json
python3 -B verify_capacity_e281.py release-v3.zip aggregate-replay-e281.json
```

The first parser builds proof DAGs and connects record key matches with union-find. The verifier uses separate proof parsing, traverses the inverted record-to-key graph breadth-first and checks the headline gate. The five generated parser and linkage tests and byte-for-byte aggregate replay passed. The protocol was frozen before the archive was opened, with SHA-256 `66c63c0777320c2400ddb4b7ed2fa818ae5dfd08274bd55001faaff64ebb57b3`.
