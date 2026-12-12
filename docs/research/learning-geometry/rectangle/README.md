# What does a weak interaction actually cost?

At the point $(1,-1,1)$ the correct probability of class one is 40.13%. At $(4,-1/4,1)$ it is still 40.13%. A query trained with Adam gave mean forecasts of 39.38% and 56.62%. Across the 512 runs, even the average prediction changed sides.

![The probability on a constant-product curve crosses one half. Most of the rise in the loss comes from errors other than the mixed coefficient.](rectangle.png)

[Change the units interactively](https://www.raulv.dev/KAM/query-scale.html) · [Exact specification](PROTOCOL.md) · [Scores](DECOMPOSITION.json) · [Lean](RectangleRisk.lean) · [Axiom audit](RectangleRisk.audit)

## Four predictions, one coefficient

Choose magnitudes $a,b>0$ and a third input $h=\pm1$. Flip the signs of the first two inputs independently. In order $++,+-,-+,--$ the true log odds are $0.6h+w_i ab$, where $w=(1,-1,-1,1)$. Let $p_i$ be the corresponding probabilities. A query gives four log odds $q_i$. Its mixed coefficient is

$$c(q)=\frac{q_1-q_2-q_3+q_4}{4}.$$

The correct coefficient is $ab$. The other three directions in this four-dimensional score vector are a common shift and one separate effect for each sign. A model can get the interaction exactly right and still predict the wrong class by adding a large common shift.

We can ask how well *any* model could predict while retaining exactly the learned interaction on this one rectangle. Write $m$ for the mean true probability. Choose the unique $u$ solving

$$\frac{\sigma(u+c)+\sigma(u-c)}2=m,\qquad r_i=u+w_i c.$$

The left side is strictly increasing from zero to one. Solving the quadratic in $\exp u$ gives

$$u=\tfrac12\operatorname{logit}(m)+\operatorname{asinh}\left(\frac{(2m-1)\cosh c}{2\sqrt{m(1-m)}}\right).$$

At these projected logits the probability errors $\sigma(r_i)-p_i$ are proportional to $w_i$. This matters because the remaining error in the logits $q_i-r_i$ is orthogonal to $w$. The first-order term in the log loss therefore cancels exactly.

## Exact loss accounting

Let $R$ be expected binary log loss on the four corners, averaged equally. Subtract $R(r)$ from $R(q)$, adding and subtracting $\sigma(r_i)(q_i-r_i)$ in each summand. The result is

$$R(q)-R(p^\star)=
\underbrace{R(r)-R(p^\star)}_{\text{minimum excess at fixed interaction}}
+\underbrace{\frac14\sum_i D_{\rm KL}(\operatorname{Bern}(\sigma(r_i))\Vert\operatorname{Bern}(\sigma(q_i)))}_{\text{remaining excess}},$$

where $p^\star$ denotes the vector of true logits. KL is nonnegative. The lower bound is attained by $r$, even though one trained query might be unable to realize all these independent rectangle optima. This is an oracle diagnostic that knows $m$. It gives no estimator of $m$ for a new document.

| Increase from training range to $(4x,y/4)$ | Total | Minimum cost at fixed interaction | Remaining cost | Remaining minus half of total |
|---|---:|---:|---:|---:|
| SGD | 257.21 | 39.82 | 217.40 | 88.79 [72.16, 105.42] |
| Adam | 153.38 | 45.72 | 107.66 | 30.97 [23.07, 38.86] |

All values are millinats per example. Each row compares the same 512 training streams under two input distributions. The last column uses the prescribed paired mean and 2.60 standard errors for four contrasts. The remaining cost accounts for **84.5% with SGD and 70.2% with Adam** of the increase. This is a difference of two decompositions. It is not a fraction of the network's parameters or evidence for a single physical cause.

Changing the interaction alone is a different intervention. Replacing $c$ by $ab$ and keeping all other coordinates fixed leaves rescaled excess loss of 193.91 and 97.13 millinats with SGD and Adam. There is no reason for this to equal the last KL term. The latter compares against an optimized common intercept at the original coefficient.

## A second bound from the weights

Take the fitted score $q=\beta^\top(1,x,y,h)+\sum_j v_j\,\mathrm{SiLU}(U_j^\top(x,y,h))$. The affine part cancels. Subtracting $t/2$ from SiLU also leaves the mixed coefficient unchanged. The residual $g(t)=t(\sigma(t)-1/2)$ satisfies $|g'(t)|\le 1/2+1/e$ because $|t|\sigma'(t)\le |t|\exp(-|t|)$. Pairing corners along the shorter projected edge gives

$$|c(q)| \le D=(1/2+1/e)\sum_j |v_j|\min(|U_{jx}|a, |U_{jy}|b).$$

Set $c_0=\min(D,ab)$ and recompute $u$ at $c_0$. The positive-sign forecast is at most its true probability because at fixed mean the positive forecast increases with $c$. For every score with $c(q)\le c_0$ the extra first-order term is $(\sigma(u+c_0)-p_+)(c(q)-c_0)\ge0$. If $D\ge ab$ use the ordinary Bayes bound. At scale four the mean lower bounds on excess loss are 17.96 and 23.31 millinats. At scale 128 they reach 106.10 and 106.58. These are bounds using each fitted set of weights, not uniform bounds over all parameters.

Lean checks the nonnegative logistic tangent gap, cancellation, fixed-coefficient identity, sharp capped optimum conditional on the mean and ordering, and the sum of corner bounds given per-feature edge inequalities. The analytic derivative estimate, closed form for $u$, and numerical integration are outside the Lean proof.

## Reproduction

The original generator is in [study.py](study.py). The [replay](rectangle.py) uses the same generator, seeds, query and optimizer steps. Its [reducer](reduce.py) checks each original forecast metric for all five checkpoints, all three original panels and both optimizers. We obtained zero maximum discrepancy in the original scores. Across the stress grid the largest pointwise constraint or decomposition residual was below $8\times10^{-14}$ in float64. The integrals use 12 Gaussian nodes per magnitude and all signs. The shifts were already known, so this checks mechanism on previously examined data.

Run the commands in a fresh copy of this directory with NumPy, PyTorch with CUDA, and Matplotlib. Each optimizer and block pair is independent. The CPU fixture needs no GPU. The final command renders the checked-in aggregates without training.

~~~bash
python rectangle.py
mkdir -p regenerated
for opt in sgd adam
do
  for block in 0 1
  do
    python study.py bind "$opt" "$block"
    python rectangle.py "$opt" "$block"
  done
done
python reduce.py . . regenerated
python plot.py
~~~

The [interactive data](surfaces.json) contain the mean logits at 97 by 81 points for $h=1$ rounded to four decimal places, stored as integers divided by 10,000 for display. Each slider position uses separately evaluated corner logits and mean probabilities from the 512 streams. Averaging probabilities is different from applying sigmoid to the average logit.
