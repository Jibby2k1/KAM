# Effective covariance matcher

Use column vectors $x_i,y_i\in\mathbb R^4$, and let $\pi,\sigma$ be candidate partner permutations over a family of size $n$. The learned covariance score under partner assignment $\pi$ is

$$\sqrt n\sum_j w_j\operatorname{Cov}_{i\in\{1,\ldots,n\}}(l_j^\top x_i,r_j^\top y_{\pi(i)}).$$

The two permutations have exactly the same right-feature mean. The common centered-mean product cancels when we subtract their scores. Factoring the resulting sum gives

$$M=\sum_j w_j l_jr_j^\top,\qquad D=\frac{1}{\sqrt n}\sum_i x_i (y_{\pi(i)}-y_{\sigma(i)})^\top,\qquad \Delta s=\langle M,D\rangle_F.$$

Orthogonal basis changes $U,V$ send $M$ and $D$ to $UMV^\top$ and $UDV^\top$. The trace identity shows that their inner product is unchanged. Factor reordering and inverse rescalings of left and right factors also leave $M$ unchanged. This is why the diagnostic uses matrix norms, singular values, and projections defined by the two known teacher directions.

Let $P_A=aa^\top$ and $P_B=bb^\top$ for the two unit teacher directions. Applying either $P_A$ or $I-P_A$ on the left and either $P_B$ or $I-P_B$ on the right gives four pairwise Frobenius-orthogonal matrix components. The teacher piece is $\lambda ab^\top$, where $\lambda=\langle M,ab^\top\rangle_F$. Norm fractions describe parameters in function coordinates. Realized component margins also depend on $D$. If $T$ is the signed teacher contribution and $N$ the summed signed nuisance contribution, their realized squared amplitude satisfies $\mathbb E(T+N)^2=\mathbb ET^2+\mathbb EN^2+2\mathbb E TN$. The receipt reports this cross term and the corresponding stock-by-branch cross term explicitly.

For fixed family label $t\in\{-1,1\}$ and stock $m$, let $g=t(m+\langle M,D\rangle_F)$. If $g>0$ and $D\ne0$, Cauchy–Schwarz bounds the adverse signed change by $\|\Delta M\|_F\|D\|_F$. The perturbation $-t g D/\|D\|_F^2$ attains equality and reaches a tie. The smallest unrestricted perturbation has norm $g/\|D\|_F$. A tied or already incorrect margin has radius zero. A correct margin with zero $D$ has infinite radius. This is a fixed-family matrix-space calculation. It does not quantify a change to the original factor parameters or a distribution shift.

## Dictionary span and the first tangent update

The 30 learned components yield at most 16 independent entries of $M$. Its matrix rank is at most four. Form $Z\in\mathbb R^{16\times30}$ with columns $\operatorname{vec}(l_jr_j^\top)$. A particular choice of 16 atom pairs gives all 16 matrix units, so the associated determinant polynomial is nonzero. Independent factors sampled from an absolutely continuous Gaussian law therefore yield full row rank with probability one in ideal arithmetic. The actual finite-precision dictionary is audited separately by strict singular-value threshold $\sigma_i>\sigma_1\max(16,30)\,\epsilon_{64}$. The squared condition number of $Z$ also describes the ratio of extreme eigenvalues of the frozen readout tangent Gram $ZZ^\top$.

With $w=0$, the data gradient through both factor banks vanishes. For a plain SGD step on the readout with frozen atoms, the effective step is $-\eta ZZ^\top\operatorname{vec}(\nabla_M\ell)$. With independent isotropic factor initialization of variance $1/4$ per coordinate, the atom outer moment is $(I_4/4)\otimes(I_4/4)=I_{16}/16$. Consequently $\mathbb E[ZZ^\top]=(30/16)I_{16}$. Individual finite dictionaries still have different spectra. AdamW applies coordinatewise adaptation and decoupled weight decay, so the SGD formula illustrates the tangent parameterization. The diagnostic also exchanges the current coefficient vector onto the original same-seed factors. This fixed-weight checkpoint intervention depends on the inherited factor parameterization. A retrained frozen-dictionary control is needed to estimate its learning rate or generalization.

The generated fixture checks equivalent margins, independent rotations of both feature bases, four orthogonal energies, the matrix-unit span witness, the exact fixed-family perturbation direction, and rejection of a corrupted independent fit archive before any diagnostic role opens.
