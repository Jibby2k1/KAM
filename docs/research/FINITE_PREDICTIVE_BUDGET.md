# The geometry of a finite optimizer step

A copy-memory model can separate two predictions. First it estimates whether the next token belongs to the set of tokens available in memory. It then predicts the identity of the next token within the chosen set. A logistic correction to the first prediction provides a small setting where we can solve the optimizer's finite-step problem exactly.

![The exact KL boundary, Fisher approximation and both optimizer steps in a two-coordinate logistic example.](../demo/finite-predictive-budget.png)

## Measure the change in predictions

Write $z=x^T\beta+z_0$ for the original membership logit, $w=z+x^T\Delta$ for the logit after a step, and $p=\sigma(z)$. The log loss on a target $y$ is $\ell(z,y)=A(z)-yz$, where $A(z)=\log(1+e^z)$. The exact change is

```text
loss(w, y) − loss(z, y) = KL(Bernoulli(p) ‖ Bernoulli(sigmoid(w))) + (p − y)(w − z).
```

The KL term measures how far the prediction moved. The second term is the original directional gradient, which tells us whether that movement follows the labels. For example, at $z=0$, $w=\log 3$ and $y=1$, the old probability is $1/2$ and the updated probability is $3/4$. KL costs $\log(2/\sqrt 3)\approx0.144$ nats, while the linear term contributes $-\tfrac12\log 3\approx-0.549$. The resulting loss falls by about $0.405$ nats.

Over a frozen design, the average KL is a convex function $K(\Delta)$ of the parameter step. Its Hessian at zero is the model Fisher $F=\mathbb{E}[p(1-p)xx^T]$. The quadratic approximation gives the usual Fisher direction. Exact KL can then be measured along that direction and used to set the step size.

## Solve the exact constrained problem

Write $g$ for the original fitting gradient. The exact fit loss changes by $K(\Delta)+g^T\Delta$. Take a number $t$ between zero and one and fit soft labels $p+t(y-p)$ on the same observations. Stationarity of that fit gives $\nabla K(\Delta)=-t g$. If the fitted step reaches the prescribed KL budget, the multiplier $1/t-1$ certifies that it minimizes the original fitting loss among feasible steps. Any competing step must lie above the supporting plane of $K$. The Lean development verifies the Bernoulli KL identity and nonnegativity, the supporting-plane inequality over a finite observation set, and the resulting log-loss comparison. It also proves uniqueness under a strict tangent hypothesis. The numerical algorithm still has to find a feasible stationary point. [Lean development](FinitePredictiveBudget.lean) · [Axiom audit](finite-predictive-budget-axioms.txt)

## How close is Fisher in the small readout?

For a four-parameter frozen KAM head, we matched the fitting KL of each direction to 0.100 millinats per eligible token. Across three checkpoints, the exact solve gained only 0.000013–0.000017 additional millinats per fitting target over the damped full Fisher direction. The additional development gain was 0.0012–0.0044 millinats. All checkpoints used the same 3,823 fitting and 1,959 previously used development targets. These measurements describe a single step in this readout. The figure illustrates the geometry with a separate two-coordinate example and a larger KL budget to reveal the boundary's asymmetry. [Figure code](plot_finite_predictive_budget.py)
