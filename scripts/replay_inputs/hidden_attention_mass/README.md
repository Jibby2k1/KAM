# Hidden target-mass interventions in a finite attention row

Let \(p\) be the strictly positive probability vector over the visible positions of one causal query and head. Let \(A\delta=(\sum_i \delta_i,\sum_i \delta_i v_i)\), with \(v_i\) the fixed value vector in the head write being tested. Set \(E=\ker A\). For a signed statistic \(\ell\), such as indicator mass or a contrast between disjoint token groups, set \(z=P_E\ell\). All scalar products and norms here are Euclidean.

For hidden edits \(\delta\in E\) with \(\|\delta\|_2\le r\), the attainable changes in the statistic are exactly
\[
[-r\|z\|_2,\ r\|z\|_2].
\]
For any \(x\) in this interval and \(z\ne0\), the edit \(\delta=xz/\|z\|_2^2\) attains it. The zero edit covers \(z=0\). The statistic is invariant on any positive-radius hidden ball exactly if \(\ell\perp E\), or equivalently if \(\ell\) belongs to the row space of \(A\) in finite dimensions.

The entire hidden ball is in the closed probability simplex iff \(r\|P_Ee_i\|_2\le p_i\) for each coordinate. Thus its largest radius is the minimum of \(p_i/\|P_Ee_i\|_2\) over the nonzero sensitivities. An empty set permits every radius. A nonzero sensitivity attains its worst coordinate change through the corresponding negative support direction. At the minimum radius it can reach probability zero. A strict radius below the minimum keeps positive probabilities. Larger radii can still admit particular edits after a separate positivity check. The ball interval then no longer describes the whole simplex-constrained edit set.

Brunner et al. established the probability-constrained nullspace and effective attention distinction. This package gives the statistic-specific interval, its all-coordinate ball cap, and a bound separating tolerated visible discrepancy from hidden dose. Nontrivial nullspace dimension alone gives no positive lower bound on the movable mass of a chosen subset. [Brunner et al., ICLR 2020, sections 3.2–3.4](https://arxiv.org/html/1908.04211#S3)

## Tolerated write difference

Write \(T\delta=\sum_i\delta_i v_i\) on the sum-zero tangent space \(N\). Split \(\delta=e+w\), \(e\in E\), \(w\in N\cap E^\perp\). Write \(z=P_E\ell\), \(u=P_{N\cap E^\perp}\ell\). If \(\|T w\|_2\ge\sigma\|w\|_2\) on the visible subspace for some \(\sigma>0\), \(\|T\delta\|_2\le\epsilon\), and \(\|\delta\|_2\le r\), every such edit obeys
\[
s=\|w\|_2\le s_{\max}=\min(r,\epsilon/\sigma),\qquad
|\langle\ell,\delta\rangle|\le a\sqrt{r^2-s^2}+bs,\quad a=\|z\|_2,\quad b=\|u\|_2.
\]
The scalar envelope is maximized at \(s=\min(s_{\max},rb/\sqrt{a^2+b^2})\) when \(a^2+b^2>0\). If both are zero, the change is zero. The maximizer follows from the circle's tangency to the normal \((a,b)\) and monotonicity up to that point. The envelope is attained when the visible gain is isotropic at \(\sigma\) and the relevant aligned directions exist. Otherwise it is an upper bound. The extremizing directions need a separate positivity check in the simplex. Lean checks the split, write sensitivity conversion, and pointwise envelope. The scalar maximization and isotropic attainment are analytic statements and have an exact rational witness.

## Replay

    sh check.sh <built Mathlib checkout> <Lean 4.23.0> <Python 3.11>

The checker verifies package hashes, compiles with warnings as errors, compares the axiom audit, and reproduces the independent Fraction fixtures. The finite head map stacks the probability sum and the one-head value write. Projection is provided by Mathlib for the finite-dimensional kernel. The support lemma also works in real inner-product spaces with orthogonal projection.

The three-key fixture checks all 81 rational target points between \(-1/3,+1/3\), attains a face at \(r^2=1/6\), and shows a larger valid one-sided change of \(2/3\). The four-key fixture has an unchanged-write edit, a matched positive-write edit, and a zero-target sham at the same dose, along with an attained tolerant-support bound of \(11/16\). The 160-key fixture has exact value width 128 and kernel dimension 31. Its hidden and visible edits both move target mass \(1/640\) at squared dose \(1/204800\), while the visible squared write is \(1/409600\) and the hidden write is zero. The [prospective physical design](PROSPECTIVE_E692.md) has no measured model result.
