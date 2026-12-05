# Minimize predictive drift at a fixed initial answer gain

The supplied-answer loss and the complete prediction can respond differently to the same update. On the fresh Natural Questions panel, the protected edit reduced removed-view answer disturbance, while its forward KL was larger than the angular sham's. A useful correction should change the objective used to choose the direction. [Fixed-dose outcome](../EVALUATION_RESULT.md)

## Hold step size and initial gain fixed

Let (g) be the unit descent direction for the initial evidence-present loss. Work in the span of the full, protected and angular-sham directions. Choose an orthonormal basis (g,u,v) and fix the alignment (b) to the original protected edit's alignment with (g). Every candidate takes the form

[
d=b g+sqrt{1-b^2},(x u+y v),qquad x^2+y^2=1.
]

The candidate has unit norm and the same first-order evidence-present gain as the protected and angular-sham directions. The three-dimensional restriction is part of the experiment.

At stock probabilities, the Fisher energy of a logit change is its variance under the stock prediction. On the original basis articles, three paired represented logit secants can estimate a small Gram matrix for this energy on the chosen directions. The physical weight chord of each represented pair must be compared against its intended direction before using that estimate. [Target and residual Fisher components](../../../../finite_output_loss/fisher_target/README.md)

## A global quadratic certificate

In the two free coordinates (h=(x,y)), the estimated Fisher cost differs from (h^	op Hh+2ell^	op h) by a constant. For unit (h) and (h_star), its gap satisfies

[
f(h)-f(h_star)
=(h-h_star)^	op(H+lambda I)(h-h_star)
 +2[(H+lambda I)h_star+ell]^	op(h-h_star).
]

A positive semidefinite shifted matrix and zero stationarity error certify a global optimum on this circle. The Lean proof also gives an explicit bound for approximate stationarity and a small negative shifted eigenvalue. The Python implementation uses a scalar secular equation and covers the singular case by filling the missing norm in the bottom eigenspace. Numerical residuals describe the two-coordinate surrogate. Finite BF16 behavior needs its own measurement. [Checked gap and certificate](formal/AngularFisher.lean)

The first measurement is on the 16 original basis articles, with stock and the three previously frozen signed weight pairs at radius 0.05. Report the distributional Gram, each direction's measured KL and its Fisher prediction, and the difference between intended and represented weight chords. A later matched candidate must pass physical dose and angle checks and be evaluated on separate articles.
