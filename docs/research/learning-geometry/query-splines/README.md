# Learned query splines changed attention without improving prediction

Both spline models learned nonzero bends. Neither cleared the comparison with ordinary dot attention on either panel. More surprisingly, removing just the hinge terms after training lowered held-out log loss in all 16 paired starts for each spline on both panels. The improvements were small. This result supports a diagnostic observation about the fitted queries, without establishing that a particular activation is generally harmful.

![Evolution of the query transformation](curves.png)

The upper row shows the change from the identity function. The lower row removes each coordinate's best straight line before summarizing. The lines show medians over 16 fits × 2 layers × 3 heads × 32 coordinates. Shading shows coordinate variation, not a confidence interval. The bottom row uses a different scale.

## What the curves can and cannot do

For the fixed knots, each query coordinate becomes x + a + bx + Σ cⱼ max(0, x − tⱼ), with t equal to −0.75, 0 and 0.75. For the movable knots the two breakpoints are e and e+1. Their spacing is fixed. The second model changes both knot count and location freedom, so it does not isolate the effect of moving a knot.

No recorded spline had a nonpositive segment slope at steps 0, 32, 128, 256 or 512. These individual maps never folded back on themselves at those checkpoints. This helps delimit the [synthetic representation result](../spline-binding/). A fold was possible but did not appear here. Monotone changes to separate query coordinates can still rerank keys because their contributions enter a sum.

To measure how much of the update is nonlinear, fit an intercept and slope to the change from identity on 121 equally spaced points from −2 to 2. The fraction left after projection is the residual mean square divided by the original mean square. The fitted lines covered 95.88% of the fixed-knot change and 95.75% of the movable-knot change at step 512. This is a uniform-grid, pooled squared norm. It gives no direct estimate of the fraction of prediction gain or variance on actual activations.

## Ordinary next-token evaluation

All six models trained from scratch. Lower perplexity is better. Accuracy is the fraction of targets with the correct top token. The two panels contain 38,400 and 15,000 targets. These small plain decoders use no additional readers, feedback, flag features or label smoothing. Compare within this table only.

| Architecture | Abstract NLL | PPL | Accuracy | Kubernetes NLL | PPL | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Dot | 5.54243 | 255.30 | 8.807% | 6.01793 | 410.73 | 6.744% |
| Radial | 5.54029 | 254.75 | 8.795% | 6.02057 | 411.81 | 6.710% |
| Affine control | 5.54252 | 255.32 | 8.792% | 6.01837 | 410.91 | 6.749% |
| Fixed knots | 5.54235 | 255.28 | 8.799% | 6.01848 | 410.95 | 6.740% |
| Smooth SiLU | 5.54244 | 255.30 | 8.801% | 6.01846 | 410.95 | 6.739% |
| Movable knots | 5.54237 | 255.28 | 8.797% | 6.01831 | 410.88 | 6.740% |

## What did the learned terms do?

The deletion intervention keeps the learned intercept and explicit linear term, removing the hinge terms from both layers. It differs from fitting a best straight line, since each hinge can contribute to that line. Rotation moves hinge parameters by one coordinate inside each head. We restored the original query map and required the original output metrics to return exactly. The comparison is deterministic for a given trained checkpoint.

| Spline and panel | Loss saved by deleting bends, millinats per target | Simultaneous interval | Layer 1 winners changed | Layer 2 winners changed |
|---|---:|---:|---:|---:|
| Fixed · abstract | 1.649 | [1.047, 2.258] | 12.58% | 7.26% |
| Movable · abstract | 0.721 | [0.444, 0.993] | 4.83% | 3.10% |
| Fixed · kube | 2.460 | [1.603, 3.318] | 12.78% | 7.29% |
| Movable · kube | 0.967 | [0.602, 1.331] | 4.87% | 3.08% |

The winner is the highest-scoring causal key, averaged over starts, windows, prefix positions and heads. Each layer's diagnostic uses its original hidden inputs. The end-to-end loss intervention lets changes propagate. A changed winner alone does not tell us whether the correct evidence was retrieved. Rotation also improved mean loss on each panel. Both interventions change attention concentration as well as score direction.

## Comparison and audit

Each 96-wide, two-block decoder used 4,096 windows, 150 targets per window, four passes and 512 updates. There were 16 paired starts per arm and 235,929,600 target exposures across 96 models. Exposures count repeated examples. Dot and radial have 635,742 parameters. Each other arm adds 960, starting at identity. The affine control mixes three neighboring channels within each head. The smooth control replaces the three fixed hinges with SiLU. Compute was matched by exposure and schedule, not FLOPs. The 25 L4 allocations took 472 allocated GPU seconds total.

A spline had to save at least 0.005 nats per target with a positive simultaneous lower bound and at least 13 favorable starts on both panels versus dot, radial and affine. Additional checks compared the smooth control and frozen edits. None of the 24 directional tests passed. Paired intervals cross starts with abstract windows or 82 connected Kubernetes groups, using 50,000 draws per panel, with Bonferroni adjustment. An independent calculation reproduced all 24 comparisons. The interval for deletion above reverses the sign of the original comparison. No positive deployment claim follows from the reversal.

All windows were distinct. Twenty abstract windows shared at least eight consecutive tokens with training. No 16-token training matches occurred on either panel and Kubernetes had no eight-token matches. Excluding those 20 abstracts left the comparison with dot unresolved and the deletion advantage intact. Both panels had been examined in earlier research. There is no fresh-source claim.

[All metrics](metrics.csv) · [Paired intervals](gates.csv) · [Sensitivity](sensitivity.csv) · [Training](learning.csv) · [Grid calculation](curvature.csv) · [Winner changes](flips.csv) · [Architecture and training code](fit.py)

In the files S and K denote fixed and movable knots. D, R, A and G denote dot, radial, affine and smooth. Learning scores average the preceding 32 training batches. Mean seconds refer to the model training loop. The training script expects the private token arrays and one L4. Only aggregate results and code are included.
