# E191 · Mirrored annotated-candidate choice on held GAP

Each author snippet marks the pronoun and the two named candidate spans. The model chooses between them in two mirrored answer orders. Pooling averages the two signed margins after mapping them back to the same candidate. A separate complete-both metric requires independently choosing correctly in both orders. The anchor-window path keeps marked candidates and the pronoun, the prompt wrapper, and up to 32 passage tokens on either side of the pronoun. Other passage keys become inaccessible with unchanged input IDs and absolute positions.

| Frozen reader and access | Pooled exact | Pooled positive pair F1 | Pooled binary NLL | Both orders independently exact |
| --- | ---: | ---: | ---: | ---: |
| Untouched, full | 80.47% | 80.47% | 0.43552 | 54.43% |
| Untouched, anchor window | 71.88% | 72.35% | 0.55766 | 45.83% |
| KAM, full | 78.82% | 79.27% | 0.44380 | 48.18% |
| KAM, anchor window | 72.66% | 73.00% | 0.54507 | 39.41% |
| Dot, full | 78.30% | 78.95% | 0.47438 | 29.34% |
| Dot, anchor window | 72.14% | 72.96% | 0.55022 | 18.23% |

The 384 held cases come from disjoint normalized titles in author GAP test. The nearest-mention control scores **51.30%**. Untouched full context improves accuracy over the fixed window by **8.59 [4.17, 13.28]** points. The mask changes at least one key in 379 cases. The full-context KAM–dot pooled difference is **+0.52 [−1.30, +2.52]** points, with an NLL difference of **−0.03058 [−0.04403, −0.01665]**. The full-minus-window pooled accuracy interaction is **0.00 [−2.60, +2.52]** points. Checkpoint-specific and pronoun-stratified values are provided. Complete-both values are descriptive across the pinned three seeds. [Held aggregate and intervals](receipts/held/aggregate.json)

The frozen format clears the untouched development gate on 96 separately reserved validation cases at **85.42%** versus nearest mention **57.29%**. Development and held score seals precede their independent grading. Four HPG jobs complete in **0:48 / 0:03 / 4:14 / 0:05**. The source audit uses normalized title exclusions for known prior files. Complete redirect/canonical history and uncovered prior data sources remain unverified. The task supplies candidate mentions and evaluates referent choice in that format. [Development decision](receipts/dev/decision.json) · [Scheduler records](receipts/slurm-accounting.txt) · [GAP source qualification](../gap_annotated_candidate_source/README.md)

Run `python3 -B verify_public.py` to check the aggregate arithmetic and independent stage pins without data. Real prediction replay requires the original protected source inputs and seven frozen checkpoints. [Locked scoring protocol](source/PROTOCOL.md)
