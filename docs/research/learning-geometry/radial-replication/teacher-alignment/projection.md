# Which coordinates receive the training signal?

Take two normalized targets $A$ and $B$ over $V>1$ possible tokens. Freeze the scores $z$ and compare the two cross-entropies in the order $A$ minus $B$. For any perturbation $v$ of the scores, the contrast changes by exactly

$$
[\mathrm{CE}(A,z+v)-\mathrm{CE}(B,z+v)]-
[\mathrm{CE}(A,z)-\mathrm{CE}(B,z)]=(B-A)^\top v.
$$

The softmax normalizer cancels. Choosing a perturbation along each coordinate identifies the gradient difference $g=B-A$. Its coordinates sum to zero.

For the recorded token $y$, subtract the uniform vector from its basis vector to obtain $u=e_y-\mathbf{1}/V$. This axis gives equal treatment to all alternatives. The dot product $u^\top g$ is $g_y$, while $u^\top u=(V-1)/V$. Thus the projection $p$ and the residual $r$ are

$$
p=\frac{V}{V-1}g_y u,\qquad r=g-p.
$$

The projected vector exactly matches the recorded coordinate. The residual has a zero there, sums to zero over the alternatives and is orthogonal to the axis. This gives an exact split of squared length

$$
\|g\|^2=\frac{V}{V-1}(B_y-A_y)^2+\|r\|^2.
$$

For a three-token example, take $y=1$ and $g=(0.02,-0.04,0.02)$. The projection is $(0.02,-0.01,-0.01)$ and the residual is $(0,-0.03,0.03)$. The residual accounts for $0.0018/0.0024=75\%$ of the squared difference.

[Projection.lean](Projection.lean) proves the finite increment, zero sum, projection, orthogonality and energy identities. The [Lean 4.23.0 audit](projection.log) covers all 15 theorems with warnings treated as errors. The proof concerns Euclidean logit coordinates. It leaves the empirical ratios, KL decomposition, gradients after multiplication by the network Jacobian and learned behavior to separate checks.
