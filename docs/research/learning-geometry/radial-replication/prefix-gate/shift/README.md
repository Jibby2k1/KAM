# When can a frozen prefix gate survive a change of source?

A gate learned on one panel has two ways to lose its advantage. A prefix type may become less common, or the same prefix features may start favoring a different predictor. This analysis separates those two risks and allows **every** fixed blend weight as the competing policy, including the hindsight optimum on the target panel.

The guarantee is conditional. No experimental outcomes were used here. It requires a frozen gate and explicit bounds on the size of the shift or on random-panel uncertainty. The [earlier proof](../proof/README.md) supplied a probability-floor bound and a stationary scalar example. This extension removes the need for a vocabulary probability floor or scalar stationarity.

## 1. Work in blend weights

Group predictions by information available before seeing the next token. For a given group, let p and c be the probabilities the two models assign to the observed outcome. They must be positive. The mixture assigns m(x)=xp+(1−x)c, with x in [0,1]. Let F be the group's expected negative log likelihood. Choose an interior reference a and let b=a+h be the frozen gate's interior weight. Define the token slope s(a)=(c−p)/m(a) and the conditional slope D=F′(a).

Even for a nearly impossible token,

$$
 -1/a \le s(a) \le 1/(1-a).
$$

The sign cannot change with the weight. Therefore

$$
 s(a)s(b) \le 1/R,\qquad R=\min\{ab,(1-a)(1-b)\}.
$$

This is tighter than multiplying the two absolute bounds when a and b straddle 1/2. The two extreme products are approached as c/p tends to zero or infinity. Use the tangent of the loss at b, then the exact identity h[s(b)−s(a)]=h²s(a)s(b). This gives F(a)−F(b) ≥ −hD−h²/R. Adding the tangent at a for a scalar competitor x gives

$$
 F(x)-F(b) \ge A(x)=(x-b)D-h^2/R.
$$

Every argument is group-specific, including a. One can choose a=b to eliminate the quadratic penalty if a slope estimate at the gate itself is available. Weights exceedingly close to the endpoints can still weaken the guarantee.

## 2. Account for drift

Let u and w be source and target group proportions. Let d be a slope forecast made without target outcomes, with a valid interval |D−d| ≤ ε for each group. For the same comparison define

$$
 Q_j(x)=(x-b_j)d_j-|x-b_j|\varepsilon_j-h_j^2/R_j.
$$

For **known target proportions**, sum wⱼQⱼ(x). For uncertain proportions with total variation TV(u,w)=½Σ|uⱼ−wⱼ| ≤ δ, use

$$
 B(x)=\sum_j u_j Q_j(x)-\delta\left(\max_j Q_j(x)-\min_j Q_j(x)\right).
$$

Both bounds are below the target average of A(x). For the TV bound subtract the midpoint of the score range, which leaves expectation differences unchanged and limits the absolute centered score to half the range. The slope penalty is exact for the stated interval uncertainty alone. The TV penalty is exact for worst-case transfers of δ between two extreme groups with enough available mass. Lean supplies equality examples for both. The full certificate need not be tight for a particular loss table or a particular source distribution.

**Why only two numbers matter.** The target average of A(x) is affine in x. Its value anywhere in [0,1] is a convex combination of its endpoint values. Consequently the target loss of *every* scalar minus the gate loss is at least min(B(0), B(1)). A positive minimum certifies improvement. A negative bound is inconclusive. Lean's `all_fixed` accepts any enclosing range functions, so one can use exact minima and maxima or outer limits. No extrapolation to missing prefix groups is free. Include their possible slopes and their contribution to TV.

### Worked sensitivity analysis

Consider two equal source groups with a=0.5, slope forecasts −1 and +1, gate weights 0.6 and 0.4, and ε=0.02 each. For both groups R=0.2 and h²/R=0.05. At x=0 the robust scores are 0.538 and −0.458. At x=1 they reverse. The mean bound before group shift is 0.04 at either endpoint. With δ=0.01 the guarantee is 0.04−0.01×0.996 = **0.03004 nats per prediction** against every scalar, provided the stated drift assumptions hold. This is a constructed example.

## 3. Finite-sample uncertainty for a future panel

Condition on the frozen fitted policy. On each possible evaluation panel let Xₖ be the realized target average of A(k), k=0 or 1. The two random quantities may be dependent. Suppose μₖ is the expectation and Vₖ bounds the variance of Xₖ. For positive tolerances tₖ, `finite_panel` proves

$$
 \Pr\!\left[\exists x\in[0,1]:\ \text{scalar loss}(x)-\text{gate loss}
 < \min_{k=0,1}(\mu_k-t_k)\right]
 \le \sum_{k=0,1}\frac{V_k}{V_k+t_k^2}.
$$

The proof uses a one-sided second-moment inequality (Cantelli) on each endpoint and a union bound. The statement uses a finite probability space of possible panels. No per-weight or per-group multiple-testing penalty is needed for this fixed policy. If only lower bounds on μₖ are known, replacing μₖ in the threshold by these bounds weakens the conclusion safely. In particular the shift bounds above may supply these limits when applied to the distribution defining the expectations. For a total failure budget α, choosing tₖ=√(Vₖ(2/α−1)) for positive Vₖ allocates α/2 to each endpoint.

For an equally weighted mean of n independent reports with centered report contributions of second moment at most σ², use V=σ²/n. The theorem `mean_square` checks the sum bound for pairwise uncorrelated centered contributions, allowing each to have its own budget. Apply it to each centered contribution divided by n. If reports share a parent source or time shock, use independent clusters or account for covariance in V. Token count alone cannot justify this scale. A variance estimate fitted to the same outcomes is not automatically a valid upper bound. The theorem supplies no distribution-free guarantee under arbitrary shift or repeated test-driven policy selection.

## Verification

Run `sh proof.sh` with Lean and Mathlib 4.23.0 and the sibling scalar and prefix studies available. It builds both dependencies in a temporary local directory, prints source hashes and checks [Shift.lean](Shift.lean) with warnings treated as errors. The [audit](audit.log) includes 18 new theorems and 27 dependency checks. All use only propext, Classical.choice and Quot.sound. No raw data, training or cluster access is needed.
