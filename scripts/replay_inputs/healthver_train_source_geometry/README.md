# HealthVer training-source contradiction geometry

The authors release HealthVer under CC BY 4.0. Their training CSV pairs real-world claims with human-labeled scientific snippets. The fixed Git revision and an exact file checksum bind the training source. The verified terms apply to the HealthVer source used in this audit. [Authors’ terms and source](https://github.com/sarrouti/HealthVer) · [Original annotation paper](https://aclanthology.org/2021.findings-emnlp.297/) · [Pinned train member](https://raw.githubusercontent.com/sarrouti/HealthVer/b5feab16b849e78164ef30ea4f41972ebebc42c8/data/healthver_train.csv)

The train file reproduced 3,782 support records, 2,411 refutations, and 4,397 neutral records. Exact normalized claim, evidence, topic and question links yielded 64 components. The largest contains 796 of 9,880 distinct claim–snippet pairs. The released table has no report identifier or source evidence offset field, so these components describe the observed annotation table.

| Same-claim support and refute plus two annotated-neutral snippets | Claims | Exact-linked components |
| --- | ---: | ---: |
| Any word length | 136 | 30 |
| Same 24–192 word width band | 56 | 14 |
| Same band, at most four words apart | 6 | 2 |
| Exactly equal word counts | 0 | 0 |

A publisher-neutral snippet has a nondecisive annotation. Its suitability as an irrelevant donor requires independent review. Separately scoped support and refutation rows leave an exact-graph upper bound of seven families per class with near-width neutral controls. Source-document independence remains unverified. This is a count-only feasibility result for an annotation shortcut and span geometry, with no model scoring.

For a follow-up centered on publisher-specified report context, NLI4CT provides evidence indices into clinical-trial sections and an official package with a separate training annotation member. The package also contains development annotations and trial reports referenced by the test split. The competition invites research use of the training annotations. The registry publishes reuse conditions and advises checking third-party rights. [NLI4CT original paper](https://aclanthology.org/2023.emnlp-main.1041/) · [Official download instructions](https://sites.google.com/view/nli4ct/semeval-2023/get-data-and-starting-kit) · [Official competition](https://codalab.lisn.upsaclay.fr/competitions/8937) · [ClinicalTrials.gov terms](https://clinicaltrials.gov/terms-conditions)

```sh
python3.11 -B scripts/replay_inputs/healthver_train_source_geometry/verify_public.py
```

The verifier checks released source fingerprints and count arithmetic. The exact CPU census can rerun against the hash-pinned private training member. The archive contains only source commitments, replay code and aggregate counts. [Exact aggregate](../../../results/general_benchmarks_evidence_loss/ld-healthver-train-source-geometry.json)
