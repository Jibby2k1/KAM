# Where the matched MMLU advantage comes from

The published scorecard uses all **14,042** MMLU test questions. Reuse the original one-letter decisions from the untouched model and three seed-matched KAM and dot fits at KL 0.5. Verify matching source, prompt lengths, contexts, item indices and subjects for every recorded decision. Use the benchmark authors' taxonomy with 57 subjects in four domains. The regrouped analyses are retrospective and use the same questions as the overall scorecard. [MMLU authors' pinned taxonomy](https://github.com/hendrycks/test/blob/1668818d3b9730255f587f72792441528b991b80/categories.py) · [Original KL comparison](BENCHMARKS.md#intermediate-kl-at-the-lower-learning-rate)

## Paired results by subject weighting

Item weighting gives each question the same weight. Subject weighting gives each of the 57 subjects the same weight. The bootstrap preserves paired seed changes on each item. The fixed-subject interval resamples items within each published subject. The subject-mix interval additionally resamples subjects, and so measures sensitivity to which subjects the benchmark uses.

| Group | Questions | Untouched | KAM | Dot | KAM − dot points [subject-mix 95%] |
|---|---:|---:|---:|---:|---:|
| Full, item weighted | 14,042 | 61.19% | 61.40% | 60.57% | +0.83 [+0.26, +1.42] |
| Full, subject weighted | 14,042 | 61.71% | 62.22% | 61.52% | +0.70 [+0.08, +1.33] |
| STEM | 3,018 | 46.75% | 47.84% | 46.42% | +1.41 [+0.34, +2.50] |
| Humanities | 4,705 | 56.51% | 55.95% | 55.15% | +0.80 [−0.26, +1.85] |
| Social sciences | 3,077 | 72.44% | 72.64% | 72.14% | +0.50 [−0.56, +1.76] |
| Other | 3,242 | 70.76% | 71.26% | 70.64% | +0.63 [−0.55, +1.92] |

All three seeds favored KAM over dot overall. KAM led on 36 subjects, tied on four and trailed on 17. Its pooled advantage over untouched Llama was **0.20 points**. The exploratory domain intervals are unadjusted, and this is one zero-shot prompting and batch layout. Grouping the same benchmark cannot establish transfer to other science datasets. On GPQA Diamond, the scorecard favors dot by 2.86 points. [Per-subject results, source hashes and both intervals](../../results/general_benchmarks_evidence_loss/mmlu-llama3-domain-summary.json) · [Reproducible analysis](../../scripts/summarize_kam_mmlu_domains.py)
