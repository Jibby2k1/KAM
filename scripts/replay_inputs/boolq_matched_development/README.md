# BoolQ yes/no reading

Score all **3,270** author development questions with the same frozen Llama 3 8B Instruct and three KAM–dot pairs. Each reader scores the next-token completions Yes and No under three prompts. Full includes the original title and passage, title-only removes the passage, and question-only removes both fields. The original author text, keys and grouping stay in owner custody. The author storage endpoint returned 403. A public copy matched the published TensorFlow checksum and exact 2,238,726-byte length. [Author release](https://github.com/google-research-datasets/boolean-questions) · [TFDS checksum](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/bool_q/checksums.tsv) · [Immutable public copy](https://huggingface.co/datasets/ronanhansel/data-reeval-multi/commit/58b70b19c490455cccb510d368545e35d3c1d088)

| Reader | Full accuracy | Title only | Question only | Full balanced accuracy | Full AUROC | Full NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched Llama | 81.13% | 65.90% | 57.19% | 83.62% | 0.9299 | 0.5960 |
| KAM, three-seed mean | 81.21% | 65.40% | 55.89% | 83.77% | 0.9299 | 0.5471 |
| Dot, three-seed mean | 81.44% | 64.75% | 54.95% | 83.76% | 0.9305 | 0.5252 |

The paired KAM–dot full-context difference is **−0.22 [−0.62, +0.17] points**. Adding the passage above the title helps KAM **0.88 points less** than dot, with a paired difference **[−1.62, −0.12]** and all three seeds unfavorable. The intervals resample 2,650 complete title, passage and question components, conditional on the fixed training seeds. The two registered +2-point improvement gates miss. Both fitted readers improve full-context NLL relative to the untouched checkpoint. [Complete metrics, including per-class F1, MCC, Brier and ties](ordinary-v1.safe.json) · [Prospective](stage-v1/PROSPECTIVE_E380.md)

HPG RTX array 53822986 and CPU qualification 53822987 completed. Every reader scored 9,810 ready-token prompts, with maximum generated reference error zero in every registered width. The two owner-only grades independently reproduce the aggregate after the byte-exact qualification replay. [Source and grouping custody](source.safe.json) · [GPU readout and timing seal](qualification-v1.safe.json) · [Metrics conventions](metrics-v1/HANDOFF_METRICS_E380.md)
