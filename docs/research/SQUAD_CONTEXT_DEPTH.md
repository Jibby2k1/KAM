# Target relocation at 1K, 4K, and 8K

The frozen first-token margin led the learned evidence probes when the paragraph and prompt length were held fixed on the SQuAD transfer slice. Test whether that ranking advantage depends on the distance from the target paragraph to the question. This is a controlled stress test of the two attention readers. [Short-context transfer](SQUAD_LENGTH_MATCHED_TRANSFER.md#hipergator-results)

The same supported and unanswerable questions refer only to the designated target passage. An explicitly out-of-scope appendix draws tokens from independent publisher training articles. At each width, swap the order of the exact target and appendix blocks while leaving the instruction and question suffix fixed. Both questions in a pair use the same document tokens at the same positions and have equal prompt lengths. Five pairs failed the new scaffold's length check and one was dropped to finish complete batches. The 74 retained pairs span 34 articles. An independent replay verified identical token multisets between positions and identical target-token slices. Median shifts are 691.5, 3,763.5, and 7,859.5 tokens at the three widths. [Relocation proof](TokenRelocation.lean) · [Frozen inputs and digests](../../results/general_benchmarks_evidence_loss/squad-context-depth-manifest.json)

Compare the frozen 32-query and full-Flash readers with the original margin, joint probe, paired-only probe, and blend on the same inputs. Use the same three frozen HPG checkpoints. At each width and position, report article-weighted ranking with half credit for ties and paired article-bootstrap contrasts. The primary geometry contrasts are first versus last at 8K and 32-query versus full Flash at each 8K position. Time the synchronized first decision over identical batches of four. This experiment measures ranking under an explicitly scoped distractor intervention. [Builder](../../scripts/prepare_kam_squad_context_depth.py) · [GPU runner](../../scripts/eval_kam_squad_context_depth.py)

## HiPerGator results

All nine RTX PRO 6000 jobs completed. At 8K, putting the same target last improved the first-token margin by **12.34 percentage points [3.43, 21.57]** with the 32-query reader and **10.87 [1.96, 19.85]** with full Flash. The result shows position sensitivity in both readers even though both receive the same evidence tokens. The paired-only score had the biggest placement effect under the 32-query reader, **17.48 points [6.37, 29.41]**. The exploratory difference between that placement effect and the full-Flash placement effect was **+9.64 points [−2.78, +22.88]**. The comparison leaves the additional sensitivity specific to the shortlist unresolved. [All article-weighted estimates and intervals](../../results/general_benchmarks_evidence_loss/squad-context-depth-summary.json)

| 8K reader and target position | Original margin | Paired-only probe | Joint probe | Blend | First decision p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32-query Flash, first | 71.32% | 53.92% | 57.52% | 70.75% | 1,638 / 1,647 ms |
| Full Flash, first | 73.45% | 62.58% | 61.93% | 74.02% | 1,815 / 1,823 ms |
| 32-query Flash, last | 83.66% | 71.41% | 65.85% | 80.39% | 1,637 / 1,648 ms |
| Full Flash, last | 84.31% | 70.42% | 67.65% | 85.29% | 1,812 / 1,825 ms |

The 32-query window reduced the 8K median first-decision latency by **9.8%** with the target first and **9.6%** with the target last. With the target first, the difference in original-margin ranking versus full Flash was **−2.12 points [−9.89, +5.47]**. With the target last it was **−0.65 [−5.47, +3.84]**. The original margin's wider uncertainty with the distant target leaves its speed–quality comparison open on this 34-article panel. For the blend, full Flash led at the last position by **4.90 points [0.65, 9.48]**. The timed forward includes all four score calculations and stops at the first decision. [Verified GPU outcomes](../../results/general_benchmarks_evidence_loss/squad-context-depth-outcomes.json.gz) · [Slurm submissions](../../results/general_benchmarks_evidence_loss/squad-context-depth-scheduling.json)

![Answerability ranking under matched target relocation for the margin and paired-only score](../../results/general_benchmarks_evidence_loss/squad-context-depth.png)
