# Which gate directions does a word leave uncertain?

At one fitted gate, ask how much of a tiny perturbation an exact expectation–maximization (EM) update would preserve. A direction that disappears in one step has retention zero. A direction with retention near one can persist through many updates. The answer depends on how strongly the observed word distinguishes the two components **along that direction**, and on the ridge penalty.

[Lean proof](MixtureSpectrum.lean) · [Checked compiler and axiom record](MixtureSpectrum.audit) · [Gate objective and solver](gate_example/matched_gate.py)

![The fitted gates show very different local contraction rates. A ten-step check and a direct perturbation agree across the three seeds.](../demo/gate-spectrum.png)

## The experiment

We went back to **training data only** after the [four-gate study](MATCHED_GATES.md). For each of three seeds we kept the four fitted gates, the decoder and all 109,449 training tokens from 128 web hosts fixed. Give a gate a tiny push, then use the same observed words to estimate the hidden source and refit the gate. Which changes disappear, and which linger?

Each row below reports the slowest direction of the local EM map. The final column is the mean of the three tenth powers. A high value means a small displacement persists, which makes it harder to correct by this particular update. The fitted models themselves used Newton updates.

| Gate | One-step retention range | Ten-step retention range | Mean after ten |
|---|---:|---:|---:|
| Free | 0% | 0% | 0% |
| Floor | 99.61–99.67% | 96.1–96.8% | 96.4% |
| Reweighted mixture | 98.87–99.01% | 89.2–90.5% | 90.0% |
| Original votes | 80.85–82.21% | 11.9–14.1% | 12.9% |

Free is an instructive control. Each training word fully identifies its side of the split, so re-estimating the gate takes no information from its previous setting. Free still predicted worse on the held essays than the original-vote gate. **How quickly an iteration forgets a perturbation and how well its fixed point predicts are different questions.**

The [classical missing-information analysis of EM](https://www.tandfonline.com/doi/abs/10.1080/01621459.1991.10475130) motivates this check. The specific contribution here is a calculation for the fitted memory gate, a formal check of the conditional mode identities and a paired nonlinear perturbation test.

## Checking the calculation

We solved the symmetric generalized problem below and normalized each direction in the complete curvature metric. Across four gates, three fits and 14 modes there were 168 directional checks at each of two radii. Each check pushed both ways, recomputed posterior probabilities and solved a new penalized logistic regression to maximum gradient component at most 2 × 10⁻¹⁴. Dividing the difference by twice the radius gives a finite estimate of the whole response vector. Cross-direction movement counts toward the error.

At radii 10⁻⁵ and 2 × 10⁻⁵ the largest discrepancies in the complete curvature norm were below 1.7 × 10⁻⁹. We repeated the nonlinear update ten times in each fit’s slowest direction at the smaller radius. All twelve full errors stayed below 7.6 × 10⁻¹⁰. These are numerical checks on a fixed sample. No resampling interval is implied by the spread across seeds. Sorted positions can correspond to different directions in different fits.

The largest gradient component at the original fits was below 2.3 × 10⁻¹². The smallest penalized observed Hessian eigenvalue was about 0.0002. An independent symmetric whitening recovered all the one-step factors to within 2 × 10⁻¹³. A fixed change of basis, transforming the penalty with the coordinates, left each spectrum unchanged to within 7 × 10⁻¹³. Tiny negative values around zero reflect roundoff. The plot clips them at zero.

## From the fitted loss to an EM map

Use the $n>0$ eligible rows of the fit split. Hold the components, offsets and preprocessing fixed. The design $X$ in `_design` has 14 columns. They are the intercept, standardized stock event log odds, six standardized hinges of those odds and six prefix descriptors standardized on the fit set. Let $x_i^\top$ be row $i$. For the observed word, let $L_i,U_i\ge 0$ be the two probabilities in `_lines`, with $L_i+U_i>0$. The free gate uses stock event log odds as its offset $o_i$. The other three use stock copy log odds.

$$
t_i(\beta)=o_i+x_i^\top\beta,\qquad
g_i=\sigma(t_i),\qquad
q_i=(1-g_i)L_i+g_iU_i,\qquad
r_i=\frac{g_iU_i}{q_i}.
$$

Here $r_i$ is the posterior probability that the upper component supplied the word. If either component assigns zero probability, the posterior is the constant zero or one. The identities $\partial_t g=g(1-g)$ and $\partial_t r=r(1-r)$ remain valid in both cases.

The smooth penalized objective used by `_solve` is

$$
\ell(\beta)=-\frac1n\sum_i\log q_i(\beta)+\frac{\rho}{2}\|\beta\|_2^2,
\qquad \rho=2\times10^{-4}.
$$

The intercept is penalized too. Differentiating gives the gradient in `_derivatives`, $X^\top(g-r)/n+\rho\beta$. The original solver uses a modified Newton step and line search. The following EM map is a diagnostic constructed from that same objective. Its rates apply to exact EM before deployment clipping and calibration shrinkage.

**E step.** At the current coefficients $\beta$, compute all responsibilities $r_i(\beta)$.

**M step.** Define $T(\beta)$ as the minimizer over $u$ of the expected complete negative log likelihood plus the same penalty, dropping terms independent of $u$.

$$
Q(u\mid \beta)=\frac1n\sum_i\big[\log(1+e^{t_i(u)})-r_i(\beta)t_i(u)\big]
+\frac{\rho}{2}\|u\|_2^2.
$$

The logistic terms are nonnegative. The ridge makes this objective coercive and strongly convex, so the minimizer exists and is unique. Its equation is

$$
F(u,\beta)=\frac1n X^\top[g(u)-r(\beta)]+\rho u=0.
$$

Because $F(\beta,\beta)=\nabla\ell(\beta)$, stationary points of the smooth fit are exactly fixed points of this map.

## Implicit differentiation

At a fixed point $\beta_*$, evaluate $g,r$ there. The two partial derivatives of $F$ and the Hessian of the observed objective are

$$
C=\partial_u F=\frac{X^\top\operatorname{diag}(g_i(1-g_i))X}{n}+\rho I,
\qquad
M=-\partial_\beta F=\frac{X^\top\operatorname{diag}(r_i(1-r_i))X}{n},
\qquad H=\nabla^2\ell=C-M.
$$

The ridge appears only in $C$ and hence in $H$. It is absent from $M$ because the old coefficients enter $F$ only through the responsibilities. $C$ is positive definite and $M$ positive semidefinite. Differentiating $F(T(\beta),\beta)=0$ gives $CJ=M$ with $J=DT(\beta_*)$. Invertibility of $C$ justifies this step by the implicit function theorem.

A perturbation $v$ projects each row onto the scalar $x_i^\top v$. For a generalized eigenmode $Mv=\lambda Cv$ with $v\ne 0$,

$$
\lambda=\frac{\frac1n\sum_i r_i(1-r_i)(x_i^\top v)^2}
{\rho\|v\|^2+\frac1n\sum_i g_i(1-g_i)(x_i^\top v)^2},
\qquad
\frac{v^\top H v}{v^\top C v}=1-\lambda.
$$

This quotient weights every row by its squared projection. A large average posterior variance can coexist with a direction that contracts quickly. For disjoint components every $r_i$ is zero or one and $M=0$. In that case even the full EM map is constant because the E step is independent of the old coefficients. For identical components on every row, the observed loss has only ridge curvature. Data-rich directions can then have retention near one.

## What is verified

[MixtureSpectrum.lean](MixtureSpectrum.lean) accepts real bilinear forms, a nonzero generalized mode and a positive definite observed Hessian. It checks both quotients, $0\le\lambda<1$, decay of $\lambda^k$, and orthogonality in $C$ of modes with distinct eigenvalues when $C,M$ are symmetric. Given $C(Jx,y)=M(x,y)$ for every pair, it also proves $Jv=\lambda v$, $J^k v=\lambda^k v$ and convergence of $C(J^k v,J^k v)$ to zero. In a Mathlib 4.23.0 environment run `lake env lean -DwarningAsError=true MixtureSpectrum.lean`. The audit checks each theorem under Lean 4.23.0 with warnings as errors and permits only standard axioms.

The calculus above and the following finite-dimensional argument are outside the formal proof. Whitening by $C$ makes $J$ similar to the real symmetric matrix $C^{-1/2} M C^{-1/2}$. The spectral theorem supplies a complete $C$-orthonormal eigenbasis. If $H$ is positive definite, $\|J\|_C=\lambda_{\max}<1$. Continuity of the derivative then gives a neighborhood where exact EM contracts in the **fixed** $C(\beta_*)$ norm with any chosen bound between $\lambda_{\max}$ and one. Powers describe the linearization. The nonlinear update has a higher-order remainder.

## Reading a numerical spectrum

Check stationarity and the smallest eigenvalue of the uncalibrated penalized Hessian independently. The solver permits a minimum eigenvalue as small as $-10^{-8}$, so its success flag alone cannot certify strict positivity. Solve the symmetric generalized problem $Mv=\lambda Cv$, normalize $v^\top Cv=1$, and check residuals and $C$-orthogonality. Zero observed curvature can yield $\lambda=1$. A negative observed direction permits a mode above one. Repeated or nearly repeated modes warrant interpreting the shared subspace.

These are observed-sample curvatures for a frozen design. Replacing the realized posterior variance by an expectation over the model's vocabulary defines a different information quantity. The result gives no speed guarantee for Newton or Adam, no global optimality certificate, and no guarantee of transfer to new text.

## Fourteen coefficients and thirteen directions

The fitted gates expose a second geometry issue. One column measures standardized stock log odds $z$. A second standardizes $\max(z+3,0)$. Whenever the first hinge is active on the entire training set, this hinge equals $z+3$ throughout. Centering and dividing by the training standard deviation then gives a copy of the first column.

The training minimum of $z$ across all three designs was about −1.765. None of the 109,449 rows per fit fell below −3. The maximum difference between standardized columns was below $6.4\times10^{-14}$. Direct singular value decomposition gave rank 13 at a relative threshold of $10^{-10}$ in each design. The penultimate relative singular value was above 0.00027, the final one below $1.5\times10^{-16}$. This duplicate explains a **zero** mode, separate from the slow modes in the figure.

For identical columns $x$ with weights $a,b$, the fitted contribution is $(a+b)x$. Adding $t$ to one coefficient and subtracting $t$ from the other changes nothing on those rows. Only the sum is identifiable from the likelihood. The penalty still selects an equal split, since

$$
a^2+b^2=\frac{(a+b)^2}{2}+\frac{(a-b)^2}{2}.
$$

This matters for a fair control. A single unscaled feature with weight $a+b$ pays double the minimum squared penalty. The penalty-preserving reduction uses $\sqrt2 x$ with coefficient $(a+b)/\sqrt2$. More generally the equal-and-opposite shift changes the logit by $t(x-y)$ on rows with different standardized columns $x,y$. Equality on a training design alone cannot certify equality on new inputs. [Algebra in Lean](GateRedundancy.lean) · [Compiler and axiom record](GateRedundancy.audit)

The direct training checks were exploratory after detecting the near-zero mode. In the twelve fits the largest coefficient mismatch was below $8\times10^{-14}$. An equal-and-opposite unit shift changed training logits by less than $6.5\times10^{-14}$. Replacing the column pair and coefficient pair by their respective sums divided by $\sqrt2$ changed training logits and squared coefficient norms by less than $2\times10^{-15}$. No held data were examined for this check. All four gates shared the same design within each seed. [Seed 1101](gate_spectrum/DESIGN_1101.json) · [Seed 1102](gate_spectrum/DESIGN_1102.json) · [Seed 1103](gate_spectrum/DESIGN_1103.json)

## Reproduction

The [plot program](gate_spectrum/gate_spectrum_plot.py) verifies the saved matrices by Cholesky whitening. It checks the response bounds and generates the figure using NumPy and Matplotlib. It reads the [first](gate_spectrum/SPECTRUM_1101.json), [second](gate_spectrum/SPECTRUM_1102.json) and [third](gate_spectrum/SPECTRUM_1103.json) aggregate fit records. Run the [generated CPU example](gate_example/test_spectrum.py) to repeat the nonlinear calculation on toy data. The real training observations and checkpoints stay private. [Earlier scalar proof](MIXTURE_CURVATURE.md) · [Optimizer results](GATE_ADAM.md)
