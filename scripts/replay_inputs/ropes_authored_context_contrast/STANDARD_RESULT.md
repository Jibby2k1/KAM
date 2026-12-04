# The ROPES development gain does not reproduce on the author contrasts

Across all **974 paired originals and edits** in the published ROPES contrast set, KAM’s exact-match advantage over matched dot was **+1.16** points on the originals and **+1.10** on the edits. The edited interval **[−0.90, +3.11]** stays below the registered +5-point target. The same models had gained **+8.23 [0.44, 16.43]** on the earlier 1,688-question development set. In this new comparison, the smaller gap is already present in the originals. [Earlier development study](../ropes_standard_development/README.md) · [Authors’ contrast-set release](https://github.com/allenai/contrast-sets/tree/e2b87316ba7b30093bc9ffbc340e6550cab79f67/ropes)

![Exact match before and after the edits, both-correct consistency, and the paired KAM–dot differences](../../../docs/demo/media/ropes-author-contrast.png)

## Author scores

EM is normalized exact match. Word F1 measures overlap with the author answers. Both-correct consistency requires EM for the original and the edit. The fitted rows average three matched seeds.

| Reader | Original EM | Original word F1 | Edited EM | Edited word F1 | Both correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untouched Llama | 15.30% | 34.37 | 12.32% | 26.49 | 3.80% |
| Dot attention | 20.26% | 38.96 | 15.09% | 29.26 | 6.33% |
| KAM | 21.42% | 39.58 | 16.19% | 29.96 | 6.67% |

| Paired comparison | KAM minus dot, points | Crossed 95% interval |
| --- | ---: | ---: |
| Original EM | +1.16 | [−1.64, +3.87] |
| Edited EM | +1.10 | [−0.90, +3.11] |
| Edited minus original EM advantage | −0.07 | [−2.05, +2.00] |
| Original word F1 | +0.63 | [−1.63, +2.76] |
| Edited word F1 | +0.70 | [−0.91, +2.43] |
| Both-correct consistency | +0.34 | [−1.04, +1.64] |

Individual edited EM gains were **+2.16, +1.64 and −0.51** points in the three paired fits. Holding those fits fixed and resampling source components gives **[−0.17, +2.49]** for the edited gap. The estimated change in the gap passes the predefined −5-point retention bound. The edited gain misses all three superiority requirements, so the joint robustness claim fails. Both adapted readers lose about five points of absolute EM after the edits.

The full release includes **820** pairs connected to the exact historical reservations. Their descriptive edited EM gap is **+1.46** points. The remaining **154** pairs span **21** components and show **−0.87** points. Their leave-one-component-out point estimates range from **−1.62 to −0.23**, a sensitivity calculation without a population interval. The author release supports a comparison of answer robustness across its edit mixture. The fixed-question intervention stays closed because the source did not supply enough independent eligible components. [Source scope](RESULT.md) · [Registered metrics and decisions](STANDARD_EVALUATION.md)

## Replay and receipt

The same untouched Llama 3 8B Instruct and six frozen KAM/dot adapters from the previous comparison answered **1,948** inputs per reader. After a generated output check detected a batch-shape discrepancy in the initial run, all seven readers reran using a physical batch size of eight throughout. The four distinct final rows were duplicated for execution, exact duplicate agreement held for all seven readers, and each original ordinal counted once. The scorer used the published executable EM and F1 definitions and independently reproduced all per-item and paired results. The assessment uses 8,192 draws resampling complete source components and paired fits. [Batch amendment](BATCH_AMENDMENT.md) · [Reproduction](RUN.md)

The HiPerGator GPU array was `54106951` on the Joel allocation and owner job `54108154` graded the sealed files. The prediction manifest SHA-256 is `faf6469a9c064714326918bd3cf88a58a63930a7734e20ece345405788ecd8b6`. The aggregate receipt SHA-256 is `235bfe3d868492bf5c551824505dd83c43d856c12f5f617b00fd27b04656ced9`. [Aggregate scores and per-fit receipts](ropes-standard-contrast.safe.json) · [Figure source](plot_standard_contrast.py) · [Vector figure](../../../docs/demo/media/ropes-author-contrast.pdf)
