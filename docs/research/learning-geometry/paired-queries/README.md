# Preserving information did not make paired queries predict better

We tested two ideas on small next-token models. Perhaps earlier learned splines caused harm by making attention too concentrated. Perhaps learning interactions between two query coordinates would help where independent curves did not. We found evidence for the first mechanism on both panels. Neither paired initialization beat dot attention under the registered rule.

![Intervention effects and paired uncertainty](edits.png)

## Score spread versus direction

Imagine replacing a row of attention scores by a stretched copy. Its winner stays fixed, while its softmax changes. This separates a change in how much the head concentrates from a change in the relative positions of the scores. See the [entropy derivation](../reversible-attention/). For each causal row and current layer input compute native and hinge-deleted scores. Multiply the native scores by the deleted standard deviation divided by the native one. Leave flat rows unchanged. The second layer sees the first layer's edited output. This preserves rankings locally for fixed inputs in exact arithmetic. It does not freeze downstream rankings or match entropy exactly.

| Panel and knots | Spread alone | Additional direction | Spread exceeds half the gain? |
|---|---:|---:|---|
| Abstracts, fixed | 1.491 [1.022, 1.961] | 0.158 [−0.184, 0.471] | Yes |
| Abstracts, movable | 0.698 [0.478, 0.921] | 0.023 [−0.113, 0.153] | Yes |
| Kubernetes, fixed | 1.412 [0.722, 2.111] | 1.048 [0.502, 1.624] | Unresolved |
| Kubernetes, movable | 0.629 [0.332, 0.928] | 0.339 [0.108, 0.598] | Unresolved |

Units are millinats saved per target. The two columns add to the complete deletion effect up to rounding. The decomposition follows one path. The reverse order also showed a direction benefit only on Kubernetes. Changing spread helped in all four cells. The stronger claim that it accounts for most of the gain everywhere failed. Replacing each learned curve with its least-squares straight line on 121 equally spaced points in [−2,2] actually **increased** loss by 0.119–0.520 millinats in the four cells. Dropping a hinge also removes a linear contribution. These controls rule out treating hinge deletion as a pure curvature test.

## What the paired models learned

On adjacent coordinates q the new map is q + W |Vq + b|. Each plane adds ten learned scalars and starts with W = 0. Six arms compare random perpendicular (O), independent (I), sum and difference (P), and coordinate-axis (X) directions with a smooth even response (T) and linear control (L). T and L start from O's directions. Each adds 960 parameters. Dot, radial and fixed spline reference scores are from [the matched original study](../query-splines/).

| Evaluation | Dot | O | O removed | P | P removed |
|---|---:|---:|---:|---:|---:|
| Abstracts, 38,400 targets | 255.30 | 255.20 | 254.66 | 255.19 | 254.64 |
| Kubernetes, 15,000 targets | 410.73 | 410.89 | 409.12 | 410.88 | 409.11 |
| Abstract sensitivity, 35,400 targets | 263.88 | 263.78 | 263.20 | 263.77 | 263.18 |

Perplexity is exp(mean loss). The sensitivity row excludes windows sharing any eight-token sequence with training. Removing only the paired branch changed 21.2–21.6% of first-layer winners and improved loss in all 16 starts for both O and P on both panels. Rotating the residual parameters one pair within each head also improved loss in 15/16 starts per cell. The smaller perplexities after removal are descriptive against dot. There was no registered comparison of the removed model against dot. None of 32 directional comparisons passed the 5-millinat effect, positive lower bound and 13-start rule. The synthetic initialization advantage did not transfer under these tests.

## A geometric check on every stored plane

For two inputs, each absolute-value difference equals the corresponding projected difference times a secant in [−1,1]. The residual difference therefore equals W diag(s) V times the input difference. This matrix is a convex combination of the four sign corners with weights (1±s₁)(1±s₂)/4. If every corner M has operator norm below one, the residual is a contraction. The [Lean norm bound](../reversible-attention/PairQuery.lean) then guarantees that distinct query inputs remain distinct.

All **36,864** recorded plane instances passed, across I, O, P and X, 16 starts, six checkpoints and 96 planes. These are repeated measurements, not independent trials. We used exact integer arithmetic on stored binary values to check positive definiteness of I−MᵀM, then independently checked all signs by numerical singular values. The largest observed corner norms at update 512 were 0.8052, 0.4882, 0.4952 and 0.4880 respectively. The certificate applies to the real map defined by those saved parameters. It covers neither the earlier projection nor key scoring, finite-precision execution or unobserved steps. The matrix reduction and software are outside the Lean proof.

## Evidence

Both studies used previously examined panels and 16 paired starts, 512 updates and 2,457,600 target exposures per fit. The spread study replayed 32 fits. The paired study trained 96 additional models. There were 25 successful L4 allocations each, 301 and 505 allocated GPU seconds respectively, excluding the earlier unsuccessful spread pilot. The pilot failed before score files due to roundoff. Subtracting each row maximum in double precision before scaling fixed the issue without relaxing tolerances.

Crossed bootstrap over starts and 256 abstract windows or 82 Kubernetes author/text groups covering 100 windows, 50,000 draws. Reported simultaneous 95% intervals use Bonferroni over 24 spread tests or 32 paired tests. Two implementations verified every interval. CSV effects use nats and positive favors the first named intervention. In the right plot we reverse the deletion contrast for readability. In the spread metrics, factor and flat fields are placeholders outside ND and DN.

[Spread protocol](spread/PLAN.md) · [Contrasts](spread/gates.csv) · [Metrics](spread/metrics.csv) · [Paired protocol](paired/PLAN.md) · [Contrasts](paired/gates.csv) · [Metrics](paired/metrics.csv) · [Learning curves](paired/learning.csv) · [Winner changes](paired/flips.csv) · [Geometry counts](paired/geometry.csv)
