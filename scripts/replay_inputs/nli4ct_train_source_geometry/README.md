# NLI4CT training annotations and source geometry

The authors annotate inference statements against report sections from a 2021-12-22 ClinicalTrials.gov snapshot. Their protocol derives contradiction hypotheses by rewriting entailment hypotheses. The competition specifically invites use of its train annotations for model research and refers readers to the data licence in its general terms. This count-only audit used the separate official training annotation member privately. The archive also contains development annotations and reports referenced by the test set. The registry publishes its own data reuse terms. [Original paper](https://aclanthology.org/2023.emnlp-main.1041/) · [Official competition](https://codalab.lisn.upsaclay.fr/competitions/8937) · [Official archive instructions](https://sites.google.com/view/nli4ct/semeval-2023/get-data-and-starting-kit) · [Registry terms](https://clinicaltrials.gov/terms-conditions)

The pinned official archive is 2,373,613 bytes. An initial suffix-range request stopped before accepting any bytes. The pinned commit's Git object metadata and raw HEAD agreed on archive size. Exact explicit HTTP 206 ranges then isolated the ZIP footer, central directory and sole train annotation member. The local name, bounds, compression, size and CRC were verified before hashing the decompressed train member. The range receipts record zero report, development and test payload requests.

| Training annotation restriction | Rows | Components with both labels |
| --- | ---: | ---: |
| All 1,700 labels, split 850 per class | 1,700 | 499 |
| Single report, canonical contiguous gold span | 760 | 350 |
| Single report, contiguous gold span of 1–8 lines | 287 | 130 |
| Opposite labels, same report and section, equal short line count | 256 | 128 |
| Same restriction and two equal-line internal gaps outside all annotated evidence | 8 | 4 |

All 128 opposite-label equal-width pairs point to the same gold indices. They qualify as annotations for a shared-context hypothesis study. Their line counts do not establish independent evidence sufficiency. The two-gaps check counts prospective internal index windows and omits unobserved section tails. Any matching of token widths and semantic validation of distractors requires report context. No semantic donor has been verified. [Training annotation geometry](../../../results/general_benchmarks_evidence_loss/ld-nli4ct-train-geometry.json)

A second frozen audit found eight exact decoded statement strings with both labels in the training file. Each has the same reports, section and evidence indices. Zero exact opposite-label statement pairs have distinct annotated source context. The eight conflicting observed inputs are an annotation-control finding. [Exact query context-switch counts](../../../results/general_benchmarks_evidence_loss/ld-nli4ct-train-context-switch.json)

```sh
python3.11 -B scripts/replay_inputs/nli4ct_train_source_geometry/verify_public.py
```

The public verifier checks artifact hashes, the exact acquisition range records, the generated sentinel ZIP fixture and aggregate arithmetic. For an authorized private replay, copy the replay files to a restricted directory and set file creation permissions with `umask 077`. The acquisition can then be replayed with `python3.11 -B isolate_train.py --expected-size 2373613 --confirmed-index explicit-index-receipt.json --receipt fresh-acquisition.json`. The train member SHA and governing source scope are checked by `census.py --train train.private.json --output fresh-geometry.json` and `context_switch.py --train train.private.json --output fresh-context-switch.json`. The two generated files should match the released aggregates byte for byte.
