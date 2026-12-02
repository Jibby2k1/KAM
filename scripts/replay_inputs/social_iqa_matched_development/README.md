# Social IQa with matched frozen Llama readers

All 1,954 questions from the original Ai2 validation archive were evaluated with untouched Llama 3 8B Instruct and the three frozen KAM/dot pairs. The conventional score sums each option's conditional token log likelihood with the original context and question supplied, then chooses the maximum. This is the raw accuracy in the pinned EleutherAI task. Uniform expected accuracy is one third. [Dataset paper](https://aclanthology.org/D19-1454/) · [Pinned standard score](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9/lm_eval/tasks/siqa/siqa.yaml)

| Fixed scoring rule | Untouched | KAM, mean of three | Dot, mean of three |
| --- | ---: | ---: | ---: |
| Full context, raw continuation accuracy | 48.62% | 48.60% | 47.73% |
| Full context, character-normalized accuracy | 50.92% | 51.60% | 50.09% |
| Full context, token-normalized accuracy | 50.05% | 50.14% | 48.87% |
| Full context, raw option NLL | 3.87252 | 3.61251 | 3.70334 |
| Context omitted, raw continuation accuracy | 36.85% | 36.83% | 35.99% |
| Explicit A/B/C, original order | 71.24% | 70.37% | 69.50% |
| Explicit A/B/C, six-order pooled accuracy | 72.67% | 72.23% | 71.02% |
| Explicit A/B/C, six-order pooled option NLL | 0.76652 | 0.69545 | 0.68751 |
| Explicit A/B/C, all six orders independently correct without ties | 53.38% | 50.90% | 49.06% |

The registered KAM–dot raw accuracy difference is **+0.87 points [−0.03, +1.79]**. The differences for the three fixed seeds are **+0.61, +0.92 and +1.07** points. KAM is **−0.02 [−0.82, +0.78]** points versus untouched Llama. The paired upper interval excludes the prespecified +2-point improvement on this cohort. KAM lowers raw three-option NLL by **0.09083 [0.05558, 0.12576]** nats versus dot.

The original context supplies about **11.77 points** of raw accuracy to all three readers. The KAM-minus-dot difference in that context gain is **+0.03 [−1.18, +1.23]** points. The control removes the context text and changes the positions of the remaining prompt. It does not localize an attention pathway.

The explicit letter prompt places all three options together and changes the readout. The pooled KAM–dot difference is **+1.21 [0.41, 2.01]** points. Requiring all six presentations to give a correct unique answer gives **+1.84 [0.68, 2.96]**. Untouched Llama has the highest point estimates under both criteria. The standard continuation remains the primary score.

## Source, uncertainty and operational checks

- The exact Ai2 archive matches the publisher's SHA-256. The archive contains compressed training and answer-key bytes. Source qualification decompressed only the 1,954 validation prompts. The owner grader opened the exact validation key member only after all seven result files passed the independent check. No training member was decompressed and no official test was opened.
- The three matched adapters use the same Llama checkpoint registry as PIQA and QuaRTz. There are 1,930 label-blind exact context groups. Paired 95% intervals preserve those groups and the three fit pairs. The planned denominator sensitivity uses the same draws. [Primary protocol](PROSPECTIVE_SOCIAL_IQA.md) · [Bootstrap denominator](STATISTICS_E350.md)
- HiPerGator RTX PRO 6000 array 53810612 completed 23,448 scores and 2,937 fixed-width batches per reader. All seven model slots passed the generated numerical and timing gates, with exact zero maximum observed difference between full and selected-position projections. Synchronized batch times were 125.57–128.31 seconds. This measures the evaluation workload.
- The first CPU audit looked for the registered statistics document in the audit directory. A location-only revision reused all seven original GPU results and the same statistics digest at the signed reader stage. CPU job 53813034 and the independent local check produced the same seal. Two separate local grading runs were byte-identical.

[Aggregate](aggregate.safe.json) · [Frozen reader and source scheduling](reader-receipt.json) · [Independent reader seal](seven-sealed.safe.json) · [Source receipt](source.safe.json)
