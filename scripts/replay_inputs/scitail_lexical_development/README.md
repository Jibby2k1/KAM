# E289 SciTail lexical diagnostics on author development

**The matched development task retains substantial lexical signal.** Fixed Jaccard ranks the correct premise in 9 of 13 strict pairs, ties twice and loses twice. The fitted lexical contrast wins 10 and loses 3. Both score 76.9% under the registered half-credit tie rule. The fitted contrast has lower log loss by 0.105, with a component-bootstrap 95% interval of [−0.266, +0.046]. Its balanced accuracy difference from fixed Jaccard is 0 percentage points, with a 95% interval of [−25.0, +23.3] points. The matched panel has 10 development components, so these are exploratory diagnostics. Every threshold and fitted calibration rule was fixed or fit on training data. There was no pretrained inference or test scoring.

## Ordinary source-exclusive development

The 760 development rows include 333 entailment and 427 neutral rows from 84 components. The 21,166 training rows from 1,201 components provide the only fitting and calibration data. The original official ordinary denominators were 23,596 train and 1,304 development rows. All excluded rows belong to components touching multiple official roles. The archive was read in private to reproduce the E283 source membership graph. Its test rows entered no feature vector, prediction or metric.

| Diagnostic | Balanced accuracy | NLL | Brier | 5-bin ECE |
|---|---:|---:|---:|---:|
| Train prevalence / majority output | 50.0% | .703 | .255 | .092 |
| Fixed Jaccard | 67.6% | .712 | .253 | .209 |
| Train-calibrated Jaccard | 64.3% | .607 | .210 | .092 |
| Hypothesis-only | 50.8% | .762 | .273 | .148 |
| Premise-only | 57.1% | .654 | .230 | .099 |
| Joint numeric overlap and surface features | 66.3% | .576 | .196 | .082 |

Premise-only gains 7.1 percentage points of balanced accuracy over train-majority, with a 95% clustered interval of [+2.9, +11.6] points. Its NLL change is −.049 [−.097, +.0003]. The hypothesis-only balanced-accuracy contrast spans zero. Unweighted accuracy, recall for both labels and calibration are in the aggregate. The development denominators are 532 SciQ-origin rows in 70 components and 228 other-origin rows in 14 components. All 228 other-origin rows belong to components clean of SciQ lineage.

## Matched source-exclusive development

The preregistered fixed matching produces 522 fit pairs in 350 components and 13 development pairs in 10 components. All selected views hold the original question and answer identity fixed, have exactly the same premise word-token count, and fall in the same hypothesis Jaccard bucket. The full-precision Jaccard differences within those buckets remain available to a lexical ranker. Native source labels supply the entailment and neutral directions. Both presentation orders are used for probability metrics and share each pair's component. Held hypotheses yield exactly equal hypothesis-only logits in both orders.

| Diagnostic | Balanced accuracy | Wins / ties / losses | NLL | Brier | 5-bin ECE |
|---|---:|---:|---:|---:|---:|
| Constant order probability | 50.0% | 0 / 13 / 0 | .693 | .250 | .000 |
| Fixed Jaccard difference | 76.9% | 9 / 2 / 2 | .649 | .228 | .018 |
| Train-calibrated Jaccard difference | 76.9% | 9 / 2 / 2 | .626 | .216 | .053 |
| Hypothesis-only difference | 50.0% | 0 / 13 / 0 | .693 | .250 | .000 |
| Premise-only difference | 61.5% | 8 / 0 / 5 | .726 | .253 | .105 |
| Train-fitted paired lexical contrast | 76.9% | 10 / 0 / 3 | .543 | .179 | .092 |

Five matched pairs in four development components are SciQ-origin. The other eight pairs are in six components clean of SciQ lineage. In that eight-pair stratum, fixed Jaccard scores 75.0% and the fitted contrast 62.5%. The corresponding five-pair SciQ values are 80.0% and 100.0%. These strata have too few components for a stable calibration or threshold decision. The paired ECE compresses probabilities into five bins across 26 reciprocal presentations and should be read alongside log loss and Brier score. Exact cross-source overlap with previous research cohorts remains unassessed.

## Verification and replay

The generated fixture exercised the registered overlap arithmetic, role isolation, metric accounting, lexical feature construction, cluster resampling and mirrored contrast. It detected a Jaccard numerator error in an early provisional computation. The implementation was corrected, every candidate was checked against the E283 token sets, and all reported figures come from the corrected byte-identical replay. The source graph itself matched the existing E283 implementation and its committed component and pair counts. An independent scalar check reproduced the intercept using closed-form calculations and validated reported accuracy and matched-pair counts. The aggregate includes validity flags, artifact commitments, interval counts and package versions.

Supply the pinned local SciTail v1.1 ZIP in owner-only mode. With the Python package versions in the receipt, run the following commands from this package.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest -v test_diagnostic_e289
python -B diagnostic_e289.py --archive /path/to/SciTailV1.1.zip --output fresh-aggregate.json
cmp aggregate-e289.json fresh-aggregate.json
python -B verify_aggregate_e289.py aggregate-e289.json
```

The portable package contains the frozen protocol, code, aggregate metrics and verification. Original records, per-row assignments, training weights and vocabularies were not exported.
