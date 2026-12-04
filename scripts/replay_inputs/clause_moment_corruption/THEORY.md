# The label-signed clause moment

## Population direction

Let the fixed latent teacher be \(C=uv^\top\), with unit \(u,v\). For one family of length \(L\), write \(x_i=a_i u+\epsilon_i\) and \(y_i=b_i v+\eta_i\), where \(\epsilon_i\perp u\) and \(\eta_i\perp v\) pointwise. The two candidates reuse the same full realized \(x\) and \(y\) bags and pair the clauses by permutations \(\pi,\tau\). Subtracting the two centered covariances cancels the common product of bag means. With fixed positive scale \(c_L\), the observed difference and teacher gap are
\[
D=c_L\sum_{i=1}^L x_i(y_{\pi(i)}-y_{\tau(i)})^\top,\qquad
T=c_L\sum_{i=1}^L a_i(b_{\pi(i)}-b_{\tau(i)}).
\]
The actual length runner takes \(c_L=1/\sqrt L\), chooses the two pairings, gap bin and candidate side from the latent construction before generating nuisance, and gives each family an independent symmetric stock offset. Jointly renumbering the clauses preserves \(D\). Exchanging candidates negates \(D\) and \(T\), so the label-signed contribution is invariant. Exact equality describes real arithmetic. The implemented float32 projection and matrix read have rounding. [Length runner](../clause_length_transfer/run_generated.py) · [Exact permutation formalism](../../../docs/research/PermutationCovariance.lean)

Condition on the latent coefficients and on the chosen pairings, denoted together by \(A\). Each noise mean must vanish under that conditioning, and each cross-channel moment \(\mathbb E[\epsilon_i\eta_j^\top\mid A]\) must vanish for the relevant \(i,j\). Conditional independence of the full two channel-noise arrays and zero conditional means suffice. Within-channel dependence across slots is allowed. Expanding the outer product then leaves
\[
\mathbb E[D\mid A]=T C,\qquad
\mathbb E[tD\mid A]=|T|C,\qquad t=\operatorname{sign}(T).
\]
Moreover \(\langle C,D\rangle_F=T\) pointwise because each channel's noise is orthogonal to its teacher direction. Conditional mean-zero noise across channels without zero cross-moments is insufficient for population vector recovery. For instance, for \(u=v=e_1\), two candidates given by identity and swap, and \(\epsilon_i=\eta_i=Z_i e_2\) with two independent mean-zero scalar \(Z_i\), the cross-noise term contributes \(c_L\mathbb E[(Z_1-Z_2)^2]e_2e_2^\top\). Fitting the directions or selecting partners using the observed nuisance can also invalidate the stated conditioning.

The rule stores \(H_N=N^{-1}\sum_f t_f D_f\), then optionally normalizes the matrix as a direction. It requires no learned nonlinear matcher. It acts like a first supervised direction update. A stock-free logistic fit at \(M=0\) has negative gradient \(H_N/2\). With fixed stock \(s_f\), its exact negative gradient is \(N^{-1}\sum_f t_f\sigma(-t_fs_f)D_f\). If the fixed-stock generator is independent of nuisance and symmetric conditional on the latent assignment, \(\mathbb E[\sigma(-t_fs_f)\mid A]=1/2\), so the stock-assisted expected first gradient has the same direction and half magnitude. Finite-sample stock weighting can change the direction. The construction is related to the classical label–feature correlation in one-bit estimation, with the pairing and orthogonal-noise structure giving the direction directly here. [Plan and Vershynin, one-bit correlation model](https://arxiv.org/abs/1202.1212)

## Flips weight teacher gaps

Let the observed label be \(\tilde t=t\zeta\), where \(\zeta\) is \(-1\) for a flip and \(+1\) otherwise.

- An independent flip at constant probability \(p\) gives \(\mathbb E[\tilde tD\mid A]=(1-2p)|T|C\). Below one-half the expectation keeps the teacher direction, equality removes the mean signal and above one-half reverses it.
- If the conditional flip probability \(p(A)\) depends on the teacher gap or other latent information, and the flip decision supplies no nuisance information conditional on \(A\), the population coefficient is
  \[
  \alpha=\mathbb E[|T|(1-2p(A))]
        =\mathbb E|T|-2\mathbb E[|T|p(A)].
  \]
  For \(\mathbb E|T|>0\), direction is positive exactly when the gap-weighted error fraction is below one-half. With a fixed finite assignment and realized flips, the signed teacher projection is exactly \(\hat\alpha=N^{-1}(\sum_f|T_f|-2\sum_{f:\,\mathrm{flipped}}|T_f|)\).
- A minority of corrupted labels can reverse the signal. For gaps \(1,1,3\), flipping only the last gives a \(1/3\) error rate but changes the signed gap sum from \(5\) to \(-1\). These are realizable paired gaps. For two slots, take \(a=(1,-1)\), \(b=(d/2,-d/2)\) and compare identity with swap using \(c_L=1/2\), giving \(T=d\). Swapping candidate sides for a duplicate of each example gives a balanced-label version with two flips in six.
- Nuisance-dependent flips can tilt the mean in orthogonal directions even when \(\hat\alpha>0\). The teacher projection formula remains exact, while the zero orthogonal-mean claim requires the stated conditional independence.

Independent and class-dependent label corruption are classical statistical models. The gap-dependent, two-bag calculation specifies where this collector's own direction can fail. [Natarajan et al., Learning with Noisy Labels](https://papers.neurips.cc/paper_files/paper/2013/hash/3871bd64012152bfb53fdf04b401193f-Abstract.html)

## Finite direction and robustness

Use whole-family samples as independent draws, possibly non-identical after conditioning on their fixed latent assignments and registered flip signs. The two layouts or candidates of one family do not count as independent. Let \(Z_f=\tilde t_fD_f\) and assume \(\|Z_f\|_F\le B_f\) almost surely on the declared feature scope. For instance, if each \(x\) and \(y\) has norms at most \(R_x,R_y\), then \(B_f\le 2c_LL R_xR_y\) by taking the triangle inequality over outer products. For \(H_N=N^{-1}\sum Z_f\) and \(\mu_N=N^{-1}\sum\mathbb EZ_f\), independence and the Hilbert variance identity give
\[
\mathbb E\|H_N-\mu_N\|_F
\le \frac{(\sum_fB_f^2)^{1/2}}N.
\]
Changing the \(f\)-th record moves this norm by at most \(2B_f/N\). Applying bounded differences, with probability at least \(1-\delta\),
\[
\|H_N-\mu_N\|_F
  \le r_\delta
  :=\frac{(\sum_fB_f^2)^{1/2}}N\left(1+\sqrt{2\log(1/\delta)}\right).
\]
Under common bound \(B\), this is \(B(1+\sqrt{2\log(1/\delta)})/\sqrt N\). With \(\mu_N=\alpha C\) and \(\alpha>r_\delta\), the normalized collector has positive orientation and cosine at least \(\sqrt{1-(r_\delta/\alpha)^2}\). This follows by completing the square in \(\|H_N-\alpha C\|_F^2\) along the ray through \(H_N\). [McDiarmid, bounded differences](https://www.cambridge.org/core/books/abs/surveys-in-combinatorics-1989/on-the-method-of-bounded-differences/AABA597B562BDA7D89C6077E302694FB)

Under pointwise orthogonality, there is a sharper conditional form. Write \(Z_f=\zeta_f|T_f| C + Q_f\) with \(Q_f\perp C\). Given the fixed latent assignments and nuisance-independent flips, \(\mathbb E Q_f=0\) and \(\|Q_f\|_F^2=\|Z_f\|_F^2-T_f^2\le B_f^2-T_f^2\). Apply the same norm concentration to the residual mean using these bounds. If \(\|\bar Q\|_F\le r_\perp\) and \(\hat\alpha>0\), the exact projection gives cosine at least
\[
\frac{\hat\alpha}{\sqrt{\hat\alpha^2+r_\perp^2}}.
\]
If nuisance can be chosen adversarially when deciding the \(k\) flips, compare the clean and corrupt empirical moments directly. They differ in norm by at most \(2\sum_{f\in F}\|D_f\|_F/N\le 2Bk/N\) for a common feature bound. Add that deterministic radius to the clean sampling radius. The identity for the signed scalar projection still applies.

The production generated features use projected Gaussians, so a deterministic finite global \(B\) is unavailable. The exact bound between two observed tapes under \(k\) label edits remains valid with their realized norms. A finite roster maximum does not certify future Gaussian samples. A prospective bounded-feature arm or a truncation/tail argument with its probability and bias recorded is needed for the stated bounded-differences guarantee. Simply conditioning on a realized cap can change independence or the conditional mean. Radial clipping at a fixed B preserves across-family independence and shifts the population moment by at most the mean of the excess norm above B. The bias must be bounded or checked for the clipped source. If \(\|D\|_F\) has finite second moment, the variance identity alone gives the weaker Markov radius \(r=(\sum_f\mathbb E\|Z_f-\mathbb EZ_f\|_F^2)^{1/2}/(N\sqrt\delta)\).

## A matched generated test

1. Reuse the known geometry and budget axes, with fresh nested source families at lengths 3, 4 and 6 and fresh held lengths 8, 12 and 16. Freeze the design and independent calibration stream first. Keep candidate side, relation pairing, realized per-family stock, option mirrors and the exact training prefix identical across arms. Expose only the observed labels to fitting. Keep teacher directions, teacher gaps and flip provenance with the generated-source owner until all predictions are sealed, except for the separately labeled teacher reference. Use nuisance-only source streams independent of the flip selector.
2. Compare stock-only, the unit signed moment, the normalized stock-weighted zero-step gradient, full ridge and trained-factor directions, and a teacher-direction reference. For the strongest comparison of direction, **freeze each unit matrix and solve the same one-parameter convex stock-offset logistic calibration for every direction on the same disjoint labels**, with a nonnegative scale and the same positive ridge or locked upper bound. Every candidate receives the same extra calibration budget. Use clean calibration labels across corruption arms if the aim is to test direction after common recalibration, and declare that extra clean information. An optional unconstrained signed scale is descriptive and must show its sign, since it can reverse a corrupted direction. With clean sign labels the teacher score can be separable, so unrestricted unregularized temperature fitting may have an infimum with no finite optimum. Preserve original-scale comparator scores separately if relevant to the claimed architecture result.
3. Clean, independent symmetric flips, and high-gap-only flips at the same recorded corruption count distinguish direction attenuation from reversal. Freeze the gap policy and all probabilities before generating nuisance. For the sharp qualitative check, use a synthetic gap mixture in which the designated high-gap group has under half the cases and over half the total absolute gap. Report ordinary and gap-weighted flip rates. Use fresh clean held outcomes for the controlled degradation comparison. Prespecify teacher cosine and held stock-assisted mean logistic NLL under the shared calibration; report strict both-layout accuracy, stock-free rankings and signed margins separately. Resample paired complete families conditional on the matched fixed fits. A moment matching calibrated ridge/factor NLL would support the direction-recovery explanation in this fixture. A persistent gap with equal calibration would distinguish useful fitted geometry from mere score scale. It would motivate inspection of the orthogonal residual and cross-channel moments before an architecture claim.

The Lean file checks the finite centered-bag cancellation, joint row reindexing, candidate/label swap, exact weighted attenuation, positive and zero thresholds, and the realizable-count reversal arithmetic. Conditional expectations, tail bounds and population scope are analytic. [Lean source](ClauseSignedMoment.lean) · [Axiom audit](types-axioms.txt)

The separately locked comparison fixes the source seeds, corruption count, scalar dose calibration and directional criterion before building the trial panels. [Registered protocol](PROTOCOL.md)
