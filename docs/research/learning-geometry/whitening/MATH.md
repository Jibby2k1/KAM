# What does whitening remove?

The learner sees a row of eight context coordinates $a=xA$. It gives candidate key $k_j$ the score $aPk_j^\prime$, where $k_j^\prime=Uk_j^\top$ and $U$ is the trainable query. The keys themselves stay fixed within a context. The teacher uses scores $xWk_j^\top$. Every condition has an invertible $AP$, so $U=(AP)^{-1}W$ realizes the teacher law. Conditioning changes the shape of the learning problem without changing which scores are representable.

## A fixed change of coordinates

Write the effective weight in the original input coordinates as $V=PU$. If $G$ is the gradient of the current loss with respect to $V$, then for any displacement $D$ in $U$,

$$
\langle G,PD\rangle_F=\langle P^\top G,D\rangle_F.
$$

The gradient in $U$ is therefore $P^\top G$. Moving along its negative changes $V$ in the direction $-PP^\top G$. For the symmetric inverse square root of the first training batch's uncentered input moment $C$, we have

$$
P^\top C P=I, \qquad C(PP^\top)=I.
$$

**A plain gradient on these whitened inputs is a fixed inverse-moment step on the original inputs.** This is a direction identity. Both descriptions must still use the same scalar step to give identical predictions. It does not apply to coordinatewise Adam.

Diagonal normalization replaces each coordinate by that coordinate divided by its estimated root second moment. It need not decorrelate a mixture of different axes. For example, take two independent unit-variance coordinates, scale one by $1/4$ and rotate by $45^\circ$. Choose the rotation sign so the population moment has diagonal $17/32$ and off-diagonal $15/32$. Diagonal normalization gives unit diagonal and correlation $15/17$, leaving eigenvalue ratio $16$. Full whitening gives two unit eigenvalues. In the original axis-aligned representation, diagonal normalization would already correct the population moment.

## What Fisher knows beyond input scale

For context $i$, let $b_i=a_iP$, $p_i$ be the current softmax, $k_{ij}$ the key, and $\phi_{ij}=b_i^\top k_{ij}$ the score-feature matrix. Flatten in row-major order. The exact model Fisher of the linear softmax on this batch is also the Hessian of categorical cross entropy,

$$
F=\frac1B\sum_i (b_i^\top b_i)\otimes
\left[\sum_j p_{ij}k_{ij}^\top k_{ij}-
\bar k_i^\top\bar k_i\right],
\qquad \bar k_i=\sum_j p_{ij}k_{ij}.
$$

This averages over labels drawn from the model. The observed labels provide the stochastic gradient. They do not define this covariance. The solver uses $F+0.001\,\mathrm{tr}(F)I/64$. Damping in a coordinate system can itself break invariance.

At zero logits, each of $K=12$ keys gets weight $1/K$. For independent centered Gaussian keys with covariance $I$, the expected first term in brackets is $I$. The average key has covariance $I/K$ because cross terms have zero expectation. Conditional on the training contexts and their fitted transform,

$$
\mathbb E[F_0\mid b_1,\ldots,b_B]
=\left(B^{-1}\sum_i b_i^\top b_i\right)\otimes\tfrac{11}{12} I.
$$

On the first batch under full whitening, this becomes $(11/12)I_{64}$. That is a conditional **expectation**. The realized first-batch Fisher fluctuates. A fixed transform does not whiten every future batch, and after learning, the softmax changes the key covariance in a context-dependent way. In particular, the inverse of an expectation does not give the expected inverse step.

## Why match actual KL?

Let $p$ and $p'$ be a model's distributions before and after a step, with realized logit displacement $h$. Let $t$ denote the complete teacher law. With $z=\log\sum_j p_j e^{h_j}$, the updated log probabilities are $\log p'_j=\log p_j+h_j-z$. Substitution gives

$$
D(t\Vert p')-D(t\Vert p)=(p-t)\cdot h+D(p\Vert p').
$$

The linear term can improve or worsen the loss. The other term is the cost of moving predictions. Matching this last term on training examples leaves the direction free to matter. Held movement need not match. The second-order approximation to movement is $\tfrac12\operatorname{Var}_p(h)$. Along the segment $p_s=\mathrm{softmax}(\log p+sh)$, the third derivative of the log partition is the third central moment of $h$. Its absolute value is bounded by $(\max h-\min h)^3$. Thus the quadratic approximation error in these checks is bounded by the **mean of individual cubed ranges** divided by six.

Along a fixed nonconstant positive ray, the derivative of $D(p\Vert p_s)$ is $\mathbb E_{p_s} h-\mathbb E_p h$ and the second derivative is positive variance. Consequently bisection determines a unique positive multiplier for any attainable positive budget. This optimization matches each method's own old-to-new KL on that training batch. It does not place their new predictions at equal distance from the teacher.

## Verification boundary

The [Lean source](Whiten.lean) proves seven finite algebraic statements. They cover forecast preservation given an inverse, the two input-moment identities, score displacement, gradient pullback, the tensor-product covariance identity given whitened inputs and scalar key covariance, and the finite log-score identity given normalized weights and a common log-partition change. The [compiler audit](Whiten.audit) records Lean and Mathlib 4.23.0 with warnings as errors and standard axioms. In a Mathlib 4.23.0 project, run `lake env lean -DwarningAsError=true Whiten.lean`.

The Gaussian calculation, differentiation, algorithmic convergence of bisection and floating-point implementation are outside those statements. The [fixture](fixture.py) compares the covariance and gradient with automatic differentiation on generated data. The saved trajectories allow independent checks of actual KL matching and the two finite-step identities.
