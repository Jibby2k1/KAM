# Nonrectangular banks and mixed log-partition curvature

Let \(S\) be a nonempty finite bank with active row projection \(R\) and active column projection \(C\). Assign each admissible cell a product weight \(a_i b_j\), where all field weights are positive. Normalize the masked weights to a joint probability \(p_{ij}\), with marginals \(p_{i\cdot}\) and \(p_{\cdot j}\). Lean proves

\[
S=R\times C
\quad\Longleftrightarrow\quad
p_{ij}=p_{i\cdot}p_{\cdot j}\text{ for every }i,j
\quad\Longleftrightarrow\quad
\frac{\partial^2\log Z}{\partial v_j\partial u_i}=0\text{ for every }i,j.
\]

Here \(u_i=\log a_i\) and \(v_j=\log b_j\). The equivalences hold at any single finite point and therefore characterize vanishing of the full mixed block everywhere. If an active pair is missing, the joint mass on that cell is zero and its two marginal masses are positive. Its indicator covariance and mixed derivative both equal \(-p_{i\cdot}p_{\cdot j}<0\) at every finite point. This concerns the full row-by-column derivative block. Some linear combinations can vanish on a nonrectangle. The exact signs supply no lower bound on magnitude when a marginal approaches zero.

The checked derivative applies actual row and column exponential tilts to the partition at arbitrary positive base weights. In raw mass coordinates it expands as
\[
Z(x,y)=Z+(e^y-1)C_j+(e^x-1)\bigl(R_i+(e^y-1)W_{ij}\bigr).
\]
Differentiating its logarithm first in \(x\), then in \(y\), gives \(W_{ij}/Z-R_iC_j/Z^2\) at \(x=y=0\). This is a checked iterated derivative, with no appeal to a generic softmax covariance lemma. Active rectangles recover the positive product-factor special case of E646. Zero-weight boundary supports and empty banks are outside this statement.

## Inference

Independently maximizing the **raw field logits** over the two active projections gives an exact joint additive maximum if the selected cell is admissible. This is true even on nonrectangular banks with nonzero mixed training curvature. Marginal probability modes follow a different rule. Summing weights across a field changes which row or column wins.

- On \(S=\{(0,1),(0,2),(1,0)\}\), field weights \(a=(2,1)\) and \(b=(3,1,1)\) give row masses \((4,3)\) and column masses \((3,2,2)\). The unique marginal modes choose missing cell \((0,0)\).
- On \(S=\{(0,0),(0,1),(1,0)\}\), field weights \(a=(3,2)\) and \(b=(2,3)\) give row masses \((15,4)\) and column masses \((10,9)\). The unique marginal modes choose admitted \((0,0)\) with probability \(6/19\). The joint winner has probability \(9/19\) at \((0,1)\).

Both are additive logits via \(\log a_i+\log b_j\). The first shows why independent marginal decisions can violate support. The second shows why an admissibility gate alone cannot make marginal decoding exact.

## Replay

Use Lean 4.23.0 and built Mathlib v4.23.0 at commit 37df177aaa770670452312393d4e84aaad56e7b6, with Python 3.10 or later.

    ./check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3

The warning-as-error replay audits 17 public statements using standard axioms only. It checks an exact rational fixture over all 511 nonempty masks of a 3×3 bank and five predetermined positive weight choices. The fixture independently computes both centered-indicator covariance and the bivariate partition coefficients, covering 22,995 curvature entries including 6,480 active missing-cell checks. No native data or fitting enters the package.
