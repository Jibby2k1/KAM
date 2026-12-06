# Address supervision transfers across two dated Transport report cohorts

Correct address labels improve next-token likelihood and increase eligible recovery against both matched controls in two held UK Department for Transport report cohorts. The same original final checkpoints were scored in both years. The only difference between correct labels and NLL-only dot in this comparison is the training objective.

| Cohort | Width | Correct-label PPL / recovery | NLL-only dot PPL / recovery | Shifted-label PPL / recovery | Gain over dot, nats/token | Recovery gain over dot |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 192 | 235.75 / 35.69% | 250.34 / 27.78% | 246.53 / 25.60% | 0.06007 [0.02937, 0.09488] | +7.91 [6.50, 9.71] pp |
| 2022 | 288 | 227.62 / 35.46% | 239.24 / 28.05% | 243.30 / 26.53% | 0.04981 [0.02206, 0.08328] | +7.41 [5.80, 9.00] pp |
| 2026 | 192 | 282.68 / 35.41% | 299.81 / 29.12% | 293.10 / 27.74% | 0.05883 [0.03222, 0.08919] | +6.29 [4.35, 8.32] pp |
| 2026 | 288 | 271.62 / 36.27% | 284.37 / 29.65% | 289.37 / 28.01% | 0.04589 [0.01475, 0.07522] | +6.62 [4.26, 8.86] pp |

Intervals pair report families and the three training seeds. All eight width-by-cohort comparisons meet the likelihood and retrieval criteria against their respective dot or shifted-label reference. Each cohort contains eight report families and 8,192 scored targets, with 3,139 eligible in 2022 and 3,455 in 2026. Eligible targets have a prior causal occurrence that the original lexical shortlist misses.

A fixed-checkpoint replay enabling the geometric read after the lexical read identifies an extra benefit over dot of 0.01749 [0.00205, 0.03465] nats/token at width 192 in 2022. At width 288 in 2022 and both widths in 2026, the paired intervals for that additional benefit cross zero. Better likelihood and retrieval describe the trained system. The read intervention addresses a narrower causal question and leaves the source of most intact prediction gain open on these cohorts.

The data are independent of previous scored sources under the finite exact audit. Each cohort uses text extracted under the same rules from eight official research PDFs. The scorer committed the report families, chronology, original checkpoints and 32-token overlap rules before evaluating. The audit considered 184,682,112 earlier offsets. Exact matching cannot rule out semantic overlap. Different report topics and authors can occur in the two years, so this comparison does not identify a causal effect of publication date or measure a change within the same report.

- [Source and overlap protocol](OVERLAP.md)
- [Frozen scoring protocol](SCORE.md)
- [Aggregate records and paired contrasts](summary.json)
