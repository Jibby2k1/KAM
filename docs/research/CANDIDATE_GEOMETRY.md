# What the candidate head learned to score

A learned candidate-level correction reduces perplexity from **27.827 to 27.108** on 53,999 FineWeb-Edu evaluation targets, and from **29.759 to 28.697** on 68,510 APNIC targets. The decoder, copy support and every prediction on copy misses stay fixed. A parameter-matched nonlinear score improves on affine, while training with rotated prefix similarities gives nearly the same predictions. An independent feature-group comparison identifies existing probabilities and lexical metadata as the useful inputs in this experiment.

![Candidate-score gains against frozen, affine and rotated controls, nested feature contribution, and selection curves.](../demo/candidate-geometry.png)

## Change which candidate wins

Let $S$ be the prefix-visible copy candidates and let $r_i$ be the frozen receiver's probability for candidate $i$. For $i\in S$, multiply $r_i$ by $\exp(f_i)$, where $f_i$ is the learned score residual. Renormalize the edited probabilities inside $S$ to their original total $r(S)$. Leave every probability outside $S$ unchanged. A zero residual restores the original distribution. Within support, log odds between two candidates move by $f_i-f_j$. A single interpolation strength cannot freely change all those pairwise odds. [Lean proof](CandidateTilt.lean) · [Axiom audit](candidate-tilt-lean.txt)

The inputs are the native, stock-copy and frozen active conditional log probabilities, lexical count, nearest age, best suffix depth, and two prefix-cosine summaries. Cosine compares means of frozen token embeddings in eight-token prefixes before the query and each occurrence. Counterfactual target IDs leave candidate captures and shuffle donors identical. The affine and SiLU heads have the same 80 parameters and the same predictions at initialization. Selection uses 64 hosts disjoint from 128 fitting hosts and 64 evaluation hosts. APNIC supplies 44 publication dates and was previously evaluated with the frozen scalar receiver. No APNIC scores select these heads.

| Comparison | FineWeb-Edu | Opened APNIC |
| --- | ---: | ---: |
| Frozen receiver perplexity | 27.827 | 29.759 |
| Affine candidate head perplexity | 27.196 | 28.770 |
| Nonlinear candidate head perplexity | 27.108 | 28.697 |
| Nonlinear trained with rotated similarities perplexity | 27.110 | 28.699 |
| Nonlinear gain over frozen, millinats per token | 26.189 [21.412, 31.183] | 36.361 [30.860, 42.286] |
| Nonlinear gain over affine, millinats per token | 3.243 [2.386, 4.026] | 2.558 [1.809, 3.264] |
| Nonlinear gain over rotated training, millinats per token | 0.057 [−0.163, 0.248] | 0.078 [−0.112, 0.241] |

Intervals resample hosts or publication dates with the three seeds paired. All four fitted or intervened arms preserve every copy-miss target probability. Inference rotation slightly raises loss, while training under rotation recovers essentially the same likelihood. The registered gate for the prefix-similarity learning claim fails on both panels.

## Separate the features

Refit affine and nonlinear heads with nested inputs. With only the three conditional log probabilities, the nonlinear model captures **64–72%** of the full nonlinear gain, below the prespecified 80% prior attribution threshold. Adding lexical count, age and suffix depth closes the gap. Adding prefix cosines changes the resulting gain by **−0.278 [−0.513, −0.056]** millinats on FineWeb-Edu and **−0.418 [−0.690, −0.156]** on APNIC. Both intervals lie inside the fixed ±1-millinat equivalence region. The prior-only nonlinear head still beats the prior-only affine head by **9.836** and **12.407** millinats on the two panels. Nonlinearity usefully reshapes known probabilities here. These results leave evidence-specific representation gains and fresh-source transfer open.

RTX job **55263723** completed after two feature-capture startup failures involving mixed dtypes. The failed tasks produced no scores. Turin L4 job **55263934** repeated the full models and ran the nested feature comparison. The full-arm mean NLL agrees within 0.000011 millinats per target across devices. No Bala GPUs were used. [Paired outcomes and trajectories](CANDIDATE_GEOMETRY_RESULTS.json)
