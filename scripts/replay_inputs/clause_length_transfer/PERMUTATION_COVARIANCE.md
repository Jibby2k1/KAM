# When covariance is the unique bilinear pairing term

Fix a clause count $n\geq 2$, real feature spaces, and any common external context. Suppose the part of a candidate score that can depend on the pairing is bilinear in the full left and right feature arrays. Require invariance under every common relabeling of the clause slots, for every pair of feature arrays. A constant and any additive functions of the two unordered bags may also enter the score. The two candidates under comparison share both bags.

For scalar clause features write the bilinear part as $S_C(x,y)=\sum_{i,j}C_{ij}x_i y_j$. Evaluating on two one-hot arrays reads out $C_{ij}$. Thus functional invariance gives $C_{p(i),p(j)}=C_{ij}$ for every simultaneous permutation $p$. A swap connects any two diagonal slots. For unequal ordered pairs $(i,j)$ and $(k,l)$, first swap $i$ with $k$, then swap the image of $j$ with $l$. The second swap fixes $k$ because both of its endpoints differ from $k$. These two constructions exhaust the ordered index orbits. Their shared values are $d$ on the diagonal and $o$ off the diagonal, so

$$C=(d-o) I + o\,\mathbf1\mathbf1^\top,\qquad S_C(x,y)=(d-o)\sum_i x_i y_i + o\Big(\sum_i x_i\Big)\Big(\sum_i y_i\Big).$$

This form is also sufficient for joint relabel invariance. Shared bags cancel the product of sums and every common marginal term. Since the difference of the two raw paired sums is also the difference of their centered paired sums, the candidate gap is $(d-o)n$ times the difference in population covariance. A one-hot witness makes the centered-sum gap exactly one. Take $x=e_a$ and compare $y=e_a$ with $y'=e_b$ for $a\ne b$. Both candidates have the same bags and their score gap is exactly $d-o$. This identifies the coefficient, including the zero case. If the only assumption about the marginal terms is additivity, functional invariance of the full score makes each marginal term separately invariant by setting the other feature array to zero. The same argument then applies to the remaining bilinear part.

## Vector features

For vector features each $C_{ij}$ is a matrix representing a bilinear map between the shared left and right feature spaces. The same permutation argument applies to these matrix-valued coefficients. Equivalently, test one slot and one coordinate on each side to extract each entry. Let $M=C_{aa}-C_{ab}$ for any distinct $a,b$. The gap of two pairings of common feature bags is

$$\sum_i (x_i-\bar x)^\top M\big((y_i-\bar y)-(y'_i-\bar y)\big).$$

The pair-sensitive family is one common bilinear form contracting the centered cross-covariance difference. For fixed feature dimensions $d_x,d_y$, the matrix has $d_xd_y$ potentially independent coefficients. The phrase "unique term" refers to the dependence on clause positions. The interaction matrix remains arbitrary. There is no forced scaling across different $n$ because the hypotheses concern one fixed length.

## Relationship to prior work

Maron et al. characterize general permutation-invariant graph layers. Their two-dimensional invariant space for an edge-value matrix is the same diagonal versus off-diagonal orbit distinction. Lin, RoyChowdhury and Maji already pool products of corresponding local features. Our setting adds a same-bag candidate comparison, where centering and the common all-pairs term drop out. The paired length experiments measure the consequences of representing this feature explicitly. [Invariant and equivariant graph networks](https://arxiv.org/abs/1812.09902) · [Bilinear pooling](https://www.cv-foundation.org/openaccess/content_iccv_2015/html/Lin_Bilinear_CNN_Models_ICCV_2015_paper.html) · [Length transfer](RESULT.md)

## Implication for a controlled intervention

Preserve the extracted feature bags and the stock answer margin, then change only the documented partner map inside the bilinear branch. The unnormalized score of the original assignment minus that of a swap of slots $i,j$ is exactly $(x_i-x_j)^\top M(y_{\pi(i)}-y_{\pi(j)})$. A joint relabel of both sides preserves the original gap. Together these give an intervention and an exact control with the same raw feature bags. In a native reader, qualify competence before intervention, verify that the branch alone changed, and measure whether the predicted direction survives the downstream readout. This theorem covers fixed, globally bilinear readouts with shared feature coordinates. Nonlinear contextual scoring, position-specific inputs, or re-encoding after a text edit can change the class being studied.

Lean checks the explicit two-swap orbit, necessity and sufficiency of the coefficient form, the centered-deviation identity, scalar marginal cancellation and the one-hot witness, and coordinatewise vector cancellation.

[Lean proof](../../../docs/research/PermutationCovariance.lean) · [Warning and axiom audit](../../../docs/research/permutation-covariance-lean-audit.txt)
