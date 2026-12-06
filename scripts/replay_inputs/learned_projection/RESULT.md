# Learning the missing context state

The vocabulary-wide KL write had previously carried a large fraction of the full-context model's advantage when given the true state. This experiment learned the state from a cropped causal prefix and fixed lexical retrieval. The time-ordered contextual reader predicts the full-context update measurably better than a query-only head. It misses the advancement rule on fresh web and on later regulatory issues. Adaptive copying leads the trained state readers on both.

## What was held fixed

All arms use the same pretrained SmolLM2-135M checkpoint, the same scored continuation, cropped and full position indices, and 24 lexical addresses with fixed ratings. PCA and a fixed random projection have the same width, 48. The PCA directions come from 128 training windows and retain 60.8% of the training change's energy. The ridge and nonlinear estimators predict the projected full-minus-cropped state. For the equal-width nonlinear comparison, two input streams can come from the query alone, token identity, a weighted mean of contextual donor states, or a mean and age-weighted contextual contrast. All three seeds use paired host subsamples and minibatches. Power-law or topological claims do not follow from the fitted vectors.

Validation chooses only the snapshot and proposed update scale using native next-token likelihood. The selected ordered-context prediction is then evaluated with the uniform mixture, surplus redistribution and KL projection at an identical 0.15-nat per-token protection. The archived adaptive copy uses its sealed weights and the identical fixed random basis. New web data contain 512 exact hosts absent from the earlier tapes. The new regulatory panel has 512 windows across eight GovInfo issues from October and November 2026. Eight-issue intervals resample issues. Exact adjacent token overlap is audited. The web partition identifies exact host names at acquisition and makes no claim about publisher ownership. Original foundation-model training membership is unknown. [October issues](https://www.govinfo.gov/bulkdata/FR/2026/10) · [November issues](https://www.govinfo.gov/bulkdata/FR/2026/11)

## Held likelihood

Every cell gives nats per scored token and perplexity in parentheses. All columns on each row use the same targets.

| Panel | Targets / groups | Cropped | Adaptive copy | Query | Identity | Mean context | Ordered context | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh web | 65,536 / 512 | 2.83518 (17.033) | 2.81592 (16.709) | 2.83508 (17.032) | 2.83177 (16.975) | 2.83482 (17.027) | 2.83480 (17.027) | 2.69380 (14.788) |
| Oct–Nov Federal Register | 65,536 / 8 | 2.53397 (12.604) | 2.43023 (11.361) | 2.53436 (12.608) | 2.51489 (12.365) | 2.53385 (12.602) | 2.53379 (12.601) | 2.15455 (8.624) |

Positive deltas favor the original ordered-context prediction. Bars in brackets are paired 95% host or issue intervals. A donor-swap delta measures loss increase on replaceable targets only.

| Panel | vs. adaptive copy | vs. identity | vs. query | vs. cropped on copy misses | Earlier same-token donor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh web | -0.018884 [-0.023494, -0.014661] | -0.003036 [-0.003996, -0.002154] | +0.000279 [+0.000200, +0.000356] | +0.000567 [+0.000409, +0.000723] | +0.000002 [-0.000049, +0.000053] |
| Oct–Nov Federal Register | -0.103562 [-0.116394, -0.092089] | -0.018898 [-0.021078, -0.016832] | +0.000567 [+0.000524, +0.000613] | +0.000683 [+0.000380, +0.000952] | -0.000046 [-0.000078, -0.000010] |

## Comparable classic capability probes

All scores are percentages on the same 512 source rows retained by the earlier checkpoint family. The current tokenizer retains all 512 rows per task after the exact training-window audit. HellaSwag and ARC-Easy report summed and character-normalized continuation accuracy. LAMBADA reports final-word exact greedy accuracy and target-token perplexity. Learned rows average three seed scores. These are custom zero-shot probes on pinned subsets.

| Arm | LAMBADA exact | LAMBADA PPL | HellaSwag sum / norm | ARC-Easy sum / norm |
| --- | ---: | ---: | ---: | ---: |
| Cropped | 45.12 | 8.238 | 32.42 / 40.23 | 65.23 / 57.42 |
| Full | 44.73 | 8.242 | 32.42 / 40.04 | 65.23 / 57.42 |
| Adaptive copy | 45.12 | 8.172 | 31.97 / 40.56 | 65.23 / 57.29 |
| Query | 44.66 | 8.306 | 32.49 / 40.36 | 65.17 / 57.29 |
| Token identity | 43.88 | 8.451 | 32.36 / 40.43 | 65.30 / 56.97 |
| Ordered context | 44.53 | 8.339 | 32.42 / 40.23 | 65.17 / 57.36 |

The chosen heads make only small differences to the classic probes. Both multiple-choice tasks have about 25% random-choice accuracy. The benchmark coverage here is limited to these three pinned subsets.

## What the model recovered

On fresh web, ordering gives a 6.16–6.51% reduction in full-dimensional squared state error versus writing zero across the three seeds. Token identity gives 5.63–5.90%, and query-only gives 4.05–4.49%. On later regulatory articles, token identity leads ordering on both state error and observed NLL. The ordered predictor's NLL gain over the matched query is small, and its gain on true lexical copy misses is below the practical threshold. Same-token donor replacement changes no estimated benefit on fresh web and slightly improves NLL on the regulatory role. Reversing the sign of the age-weighted contrast weakly worsens loss on both. This is evidence that the readout uses the time feature in the tested head. The effect is too small to validate causal evidence retrieval.

For the opened web validation diagnostic, the selected ordered state produces a positive first-order teacher-relative logit term of about 0.00036 nats. Its local Fisher variance is about 0.00040, and the exact teacher-relative KL gain of the unbounded tilt is about 0.00016. With the same prediction at unit scale, its first-order term grows to 0.00143 but the Fisher variance grows to 0.00636. The exact KL gain switches to −0.00164. These are the same direction at two doses, before applying the safety projection. All three selected ordered PCA heads use the smallest nonzero dose, 0.25. Correcting the output optimization is therefore distinct from matching teacher states in Euclidean geometry. In the actual bounded held reads, normalized surplus redistribution and KL projection give nearly identical likelihood at this selected dose.

For a cropped distribution (p), full teacher (r), and logit adjustment (u), the exact KL gain is
[
mathrm{KL}(rVert p)-mathrm{KL}(rVert q)=mathbb{E}_r[u]-log{mathbb{E}_p[e^u]}.
]
The first derivative in the write dose at zero is (mathbb E_r[u]-mathbb E_p[u]), and the second derivative of the subtracted log normalizer is (operatorname{Var}_p(u)). [Lean](predictive_geometry/LogitWriteGeometry.lean) verifies the exact finite identity and the variance algebra. [The finite regression proof](FiniteStatePrediction.lean) separately checks the error decomposition for predictors with a residual orthogonal to their difference, including the case of exact cell means. The proofs do not assert that the fitted networks reach these statistical optima.

[Registered comparison](PROTOCOL.md) · [Web held aggregate](receipts/web-result.json) · [Temporal held aggregate](receipts/temporal-result.json) · [Classic probes](receipts/benchmark/result.json) · [Predictive geometry](receipts/predictive_geometry/result.json) · [HPG receipts](hpg-receipts.txt)

Both held aggregates reproduced byte for byte on separate HiPerGator jobs. Feature capture, model fitting and scoring used RTX PRO 6000 GPUs outside Bala. [Replay steps](REPLAY.md).

A [matched output-KL follow-up](output_objective/RESULT.md) improves the ordered reader slightly on opened data. Token identity benefits more and adaptive copying remains strongest.
