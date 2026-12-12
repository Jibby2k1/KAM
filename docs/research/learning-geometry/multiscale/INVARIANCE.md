# What would count as learning the invariant interaction?

Changing $(x,y,h)$ to $T_s(x,y,h)=(sx,y/s,h)$ preserves the product. Under the binding law it also preserves the true probability $p=\sigma(xy+0.6h)$. The [protocol](PROTOCOL.md) checks both whether the model recovers the product and whether its prediction changes for the same latent example. These questions come apart.

* The score $0.6h$ is perfectly stable and misses the interaction entirely.
* The score $xy+0.6h+\lambda x$ has interaction ratio $R=1$ at every scale because the signs are independent. Its logit changes by $\lambda(s-1)x$. The supplied-product control can express this failure exactly.

## How much loss comes from disagreement?

For a fixed example let $q_1,q_s$ be its two logits and $m=(q_1+q_s)/2$. Write $K(p,u)$ for the Bernoulli KL divergence from probability $p$ to probability $u$, in nats. Then

$$
\frac12\sum_{i\in\{1,s\}} K(p,\sigma(q_i))
=K(p,\sigma(m))+
\frac12\sum_{i\in\{1,s\}} K(\sigma(m),\sigma(q_i))
\qquad(s\ne 1).
$$

To see this, expand each divergence as $\log(1+e^q)-p q-H(p)$, where $H$ is binary entropy. In the difference between the left side and the first term on the right, the linear and entropy terms cancel. The result is unchanged if we replace $p$ by $\sigma(m)$, proving the identity.

The last term measures disagreement alone. It vanishes exactly when the predictions coincide. Averaging the identity over paired examples separates disagreement from the error that would remain at the mean logit. The experiment scores each prediction separately. The decomposition uses the common binding probability and does not apply directly to the linear control, whose truth changes with scale.

## What counts as a new input?

At scale $s$ the two observed magnitudes occupy the rectangle

$$
[s/2,3s/2]\ \times\ [1/(2s),3/(2s)].
$$

Two such rectangles at $s,t$ overlap in positive area exactly when $1/3<s/t<3$. Equality gives only boundary contact. Thus the held factors 1.5, 2.5 and 3.5, and the descriptive factor 4, all overlap some mixed training support, as do their reciprocals. These tests use new scale factors with some familiar coordinate pairs. At 7 the first magnitude is at least 3.5 and the second at most $3/14$. Both miss the entire mixed training marginal range $[1/4,3]$. At $1/7$ they swap roles. The latent product distribution is unchanged even there.

## A finite-scale limit for raw SiLU scores

For hidden weights $u_j$, output weights $c_j$ and optional hidden biases, define $G_i=\tfrac34\sum_j |c_j u_{ji}|$ for $i=x,y$. At any scale the interaction ratio satisfies

$$
|R_s|=\left|\frac{E[xy\,q(T_s r)]}{E[(xy)^2]}\right|
\le \frac{12}{13}\min(sG_x,G_y/s).
$$

Indeed, every affine term vanishes in the numerator by sign symmetry. Subtract the linear half of each SiLU unit. Its remainder $z\tanh(z/2)/2$ has derivative bounded in magnitude by $1/2+|z|/(4\cosh^2(z/2))\le 3/4$, since $\cosh^2(z/2)\ge 1+z^2/4\ge |z|$. The remaining score can therefore change by at most $G_i$ per unit change of coordinate $i$.

At fixed magnitudes $a,b$ and fixed $h$, average the score times the product of the signs. Pairing opposite first signs bounds the absolute average by $saG_x$. Pairing second signs gives $bG_y/s$. Multiply by $ab$, average and divide by $E[a^2b^2]$. Independence, $E[a]=E[b]=1$ and $E[a^2]=E[b^2]=13/12$ give the bound.

Reaching $R\ge 0.75$ at both $f$ and $1/f$ for $f\ge1$ requires both $G_i\ge13f/16$. This is a necessary condition. Training can change the weights, so the inequality predicts no universal failure scale.

## Why a bounded success remains possible

Any globally Lipschitz score invariant everywhere under one fixed $T_f$ with $f>1$ must ignore both coordinates. Iterating the transformation bounds the score difference between two inputs differing only in $y$ by $L|y-y'|/f^n$, which tends to zero. Iterating the inverse gives the same conclusion for $x$. Finite raw SiLU networks are globally Lipschitz by the derivative bound above and the finite affine part.

Yet four raw SiLU units suffice to approximate the truth on any bounded collection of scales away from zero. Put $S(z)=\mathrm{SiLU}(z)+\mathrm{SiLU}(-z)=z\tanh(z/2)$. The score

$$
0.6h+\frac{S(\epsilon(x+y))-S(\epsilon(x-y))}{2\epsilon^2}
$$

converges uniformly on bounded inputs to $0.6h+xy$ because $S(z)=z^2/2+O(z^4)$. This construction supplies no product feature. It requires growing readout weights as $\epsilon$ shrinks and gives no guarantee that an optimizer finds them.
