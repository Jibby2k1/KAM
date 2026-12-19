# How much ordinary training restores the reader's first choice?

Suppose A is correct 55% of the time and memory always suggests A. The forecast gives memory 15% of the final probability. With enough flexibility, the reader can compensate by assigning only 8/17, about 47%, to A. That makes the combined forecast exactly right. Removing memory reverses the first choice.

What if we also train the reader to predict on its own? **With more than 10/33 of the loss assigned to standalone prediction, the optimal reader favors A again.** At exactly 10/33 it ties. Even above that threshold, with any positive weight on the combined loss, the standalone probability stays below the correct 55%.

This example illustrates a change in the target of training. It assumes a fixed context with known probabilities. Shared parameters, finite batches, limited optimization and context-dependent memory require separate experiments.

## Two controls have different roles

Write $q$ for the true probability of A, $p$ for the reader's prediction and $v$ for a fixed memory vote. Suppose $0<q,p<1$, $0\leq v\leq1$ and the memory share $a$ lies strictly between zero and one. The assisted probability is $r=(1-a)p+av$. The ordinary log loss in expectation is

$$C(q,p)=-q\log p-(1-q)\log(1-p).$$

The **restoration weight** $t$ selects the fraction of the objective assigned to ordinary prediction. It does not change the assisted probability at a fixed $p$.

$$L_t(p)=t C(q,p)+(1-t)C(q,r),\qquad 0\leq t\leq1.$$

Differentiation gives

$$D_t(p)=t\frac{p-q}{p(1-p)}+(1-t)(1-a)\frac{r-q}{r(1-r)}.$$

At $p=1/2$ in the opening example, the first unweighted derivative is $-1/5$. The second is $2/23$. Thus $D_t(1/2)=(10-33t)/115$. A negative derivative means the unique optimal prediction is higher than one half. A positive derivative means it is lower. This gives the exact threshold without fitting any model.

## Which way does the optimum move?

The derivative of the ordinary loss, $(1-q)/(1-p)-q/p$, is strictly increasing. The assisted term is also strictly increasing because the mixture preserves the ordering of probabilities. A strict supporting-line inequality follows from $\log x\leq x-1$. Any zero of the derivative therefore uniquely minimizes the risk.

* At $t=0$, whenever $m=(q-av)/(1-a)$ is strictly between zero and one, the optimum is $m$. At $t=1$ the optimum is $q$.
* For every $t>0$ up to and including one, there is a unique interior optimum $p_t$, even if $m$ is outside the feasible interval. The proof brackets it between $tq$ and $1-t(1-q)$.
* For $t<1$, the sign of the derivative at $q$ is the sign of $v-q$. An overconfident bank pushes the reader below $q$. A bank that underpredicts A pushes it above $q$. When $v=q$ the optimum is $q$ throughout.
* Increasing $t$ moves the optimum strictly toward $q$ whenever $v\ne q$. In particular, if the mixed optimum $m$ is interior and differs from $q$, then $p_t$ lies strictly between the two endpoint optima for every $0<t<1$.

For the last step compare two weights $t<u$. At a zero $p_t$ of the earlier derivative,

$$(1-t)D_u(p_t)=(u-t)\frac{p_t-q}{p_t(1-p_t)}.$$

The sign gives the direction in which the new optimum moves.

## Why averaging the endpoint predictions misses the target

Set $s=1-a$ and $g=s p(1-p)/(r(1-r))$. The mixture variance decomposes into

$$r(1-r)=s p(1-p)+a\big[v(1-v)+s(p-v)^2\big].$$

The second term is strictly positive because the reader's probability is interior. Hence $0<g<1$. Multiplying the derivative equation by $p(1-p)$ and solving at the optimum gives

$$p_t-q=k(q-v),\qquad k=\frac{(1-t)ga}{t+(1-t)gs}.$$

Here $g$ uses $p_t$ itself. This identity describes the optimum implicitly. Lean verifies the following strict bound for $0<t<1$.

$$0<k<\frac{(1-t)a}{t+(1-t)(1-a)}.$$

When the two endpoint optima are distinct and interior, dividing by $|m-q|$ gives $|p_t-q|/|m-q|<(1-t)(1-a)/(t+(1-t)(1-a))<1-t$. Thus the optimal reader is closer to the ordinary answer than a linear average of the endpoints would suggest. This last comparison is an algebraic consequence of the checked bound.

## Verification

The [derivative and risk proofs](Reader.lean), [existence and uniqueness](Interior.lean), [direction and exact switch](Direction.lean) and [shrinkage bound](Shrinkage.lean) cover a single conditional Bernoulli forecast in real arithmetic. They concern population optima. They do not establish convergence of Adam, transfer across contexts or an empirical training advantage.

Run `bash proof.sh` with Lean 4.23.0 and matching Mathlib on the import path. The [audit](audit.log) lists the dependencies of all 30 statements. Warnings are errors. Temporary compiled modules are removed after the check.
