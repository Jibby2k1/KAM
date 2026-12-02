# E374 · Radial and tangent components of a normalization edit

For finite real coordinate blocks $z=(z_0,z_1)$, write $r=\lVert z\rVert_2$, $A=\lVert z_0\rVert^2$, $B=\lVert z_1\rVert^2$, $p=v_0\cdot z_0$, and $q=v_1\cdot z_1$. Above a nonnegative clamp, the actual coordinatewise derivative of normalization along $z+t w$ is $D N_z[w]=(w-z(z\cdot w)/r^2)/r$. Contracting the derivative with any fixed cotangent $v$ gives the ordinary reverse-mode value $g=D N_z^\mathsf{T}v$. In particular $z\cdot g=0$. Below the clamp the actual derivative is $w/\mathrm{floor}$. The exact branch boundary needs separate hypotheses.

The off-block term $c=(-q z_0/r^3,-p z_1/r^3)$ is the sum of the two donor-block VJPs. It has radial pairing $z\cdot c=-(Aq+Bp)/r^3$. Its orthogonal radial and tangent squared energies are

$$
\lVert c_R\rVert^2=(Aq+Bp)^2/r^8,
\qquad
\lVert c_T\rVert^2=AB(p-q)^2/r^8 .
$$

Equal contractions give a purely radial cross term, including cases with nonzero cross norm. A weighted cancellation $Aq+Bp=0$ instead gives zero radial pairing. The orthogonal splitting and norm decomposition are exact.

For a stock tangent handoff $g$, detached edit strength $a$ and detached norm-restoration multiplier $e$, the raw edit $e(g+a c)$ has radial pairing $ea(z\cdot c)$. Positive restoration preserves the sign of a present radial component. Replacing $c$ with $c_T$ removes the radial pairing. Using the same $a$ and $e$ for both edits guarantees the same first-order normalized feature change under a direct raw-vector step. Separately restoring the two norms can change the effective tangent amplitude. A purely radial raw step has zero first-order normalized displacement above the clamp. A finite step along a mixed ray is exactly the corresponding normalized tangent step with effective scalar $t/(1+t\rho)$ when the radial coefficient is $\rho$, the scale $1+t\rho$ is positive, and both endpoints stay above the clamp.

For a direct update $z-\eta w$, the squared-radius change is $\eta(\eta\lVert w\rVert^2-2z\cdot w)$. For $\eta>0$, shrinkage, equality, and expansion follow the sign of the second factor. A tangent update leaves only the second-order radial-norm increase. The forward normalization itself is invariant under a positive common rescaling above the clamp, and its VJP with fixed cotangent is inversely scaled.

An affine shared encoder with Jacobian $J$ maps an unpreconditioned parameter step from this handoff into the exact raw displacement $-\eta JJ^\mathsf{T}w$. A symmetric metric preserves tangency when $z$ is one of its eigenvectors. When its radial image has a nonzero tangent component, that component itself constructs an input with positive radial pairing after the metric. The explicit diagonal $J$ with entries $(1,2)$ sends a tangent handoff at $(1,1)$ to a raw Gram direction with pairing $-3$. A separate first-step Adam witness at $(2,1)$ starts from tangent handoff $(1,-2)$, zero moments and no decay. Bias-corrected first-step preconditioning gives positive radial pairing $2/((1+\epsilon)(2+\epsilon))$ for every positive $\epsilon$, equal to $1/3$ at $\epsilon=1$.

These statements concern an isolated auxiliary handoff in exact arithmetic. E363 uses an additional prediction loss, shared encoder pullback, parameter-based strength and norm restoration, and a stateful optimizer. Actual raw-vector drift, optimizer behavior, losses and learning rely on empirical measurement.

## Replay

Use a built Mathlib v4.23.0 checkout at commit 37df177aaa770670452312393d4e84aaad56e7b6, pinned Lean 4.23.0 and Python 3.10 or later.

    ./check.sh /path/to/mathlib /path/to/lean /path/to/python3.11

The replay verifies the source manifest and the exact published E356 dependency, compiles with warnings as errors, and checks all 40 newly audited theorem axiom reports. It independently repeats 2,352 finite rational block cases and 7,056 edited raw-step cases. The rational fixture includes pure radial and pure tangent cross terms, finite norm-boundary outcomes, matched-direction and ray equivalences, and explicit optimizer counterexamples. It uses no datasets, model weights or training.
