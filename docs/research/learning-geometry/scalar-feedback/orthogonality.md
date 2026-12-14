# How a shift that preserves rankings can change learning

At one position let $p$ be the token probabilities before a group shift and $q$ the probabilities afterward. The target cancels when subtracting the two ordinary cross-entropy gradients with respect to logits. The difference is $d=q-p$. Inside each group the renormalization is shared, so $d_i=a_g p_i$ for a constant $a_g$ per group. The conditional loss gradient $h$ sums to zero inside each group. It is zero outside the target group and equals the conditional probabilities minus a one-hot label inside it.

The inverse categorical Fisher pairing for zero-sum logit gradients gives

$$
\sum_i \frac{d_i h_i}{p_i}=\sum_g a_g\sum_{i\in g}h_i=0.
$$

One way to see the metric is to multiply the vector whose entries are $h_i/p_i$ by the logit Fisher matrix $\operatorname{diag}(p)-pp^\top$. The result is $h$ because its entries sum to zero. A constant added to this solution has zero pairing with $d$. The ordinary Euclidean inner product in logit space need not vanish.

## A three-token counterexample

Start with three equally likely IDs. Double the unnormalized weight of the first two and let the first be the correct answer. The changed probabilities are $(2/5,2/5,1/5)$. Thus $d=(1,1,-2)/15$ and $h=(-1,1,0)/2$. In this particular example even the ordinary dot product vanishes.

Now let one parameter affect the three logits with derivatives $(u,v,0)$. The two gradients in parameter space are $(u+v)/15$ and $(v-u)/2$. Their product is $(v^2-u^2)/30$. Both signs occur. A positive product means an infinitesimal extra gradient descent step along the negative of the changed gradient lowers the conditional loss to first order. A negative product means it raises it.

![Two orthogonal output directions and their signed interaction after projection into one shared parameter](directions.png)

In a network with logit Jacobian $J$, the corresponding parameter-space product is $d^\top JJ^\top h$. Shared parameters can couple different examples as well as different tokens. Adam moments, clipping, stochastic updates and higher-order effects can change the actual response. This is a local explanation of what is possible.

[Seven Lean checks](Orthogonal.lean) · [Axiom audit](Orthogonal.log) · [Verification script](verify-geometry.sh). The proof covers the groupwise cancellation, conditional sum and example algebra given the gradient formulas. The Fisher interpretation and differential argument are derivations above.
