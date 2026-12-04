# Labelled partition agreement across thresholds

For each of the \(m\) labelled pairs let \(a_p,b_p\) be the earlier scaled and later minimax connection radii. The fraction of pairs that disagree about being in the same component at threshold \(t\) is
\[
 D(t)=\frac{1}{m}\sum_p \left|\mathbf1[a_p\le t]-\mathbf1[b_p\le t]\right|.
\]
Each pair differs exactly on the interval from the lesser radius inclusive to the greater radius exclusive. On an increasing grid containing both endpoints for every pair, summing the widths of those cells telescopes. Lean checks this finite integral with the same inclusive-edge convention as the original analysis. Swapping the finite sums and dividing by \(m\) gives
\[
 A=\int_0^\infty D(t)\,dt=\frac{1}{m}\sum_p |a_p-b_p|.
\]
This weights labelled pairs equally and differs from integrating absolute component-count change. With squared mean \(Q\), RMS \(r=\sqrt Q\), and exact maximum \(M>0\), the bounds \(Q/M\le A\le r\) follow from \(|\Delta|^2\le M|\Delta|\) and Cauchy–Schwarz. For \(M=0\), the area is zero. The simple bounds attain equality for shifts of common magnitude, and the lower bound also attains equality when shifts lie in \(\{0,M\}\).

The certified band at a fixed \(t\) is directional. A pair agrees whenever its old radius is at most \(t-M\) or greater than \(t+M\). The integrated result cannot determine which pairs occupy that band at a chosen threshold. A single prescribed threshold can separate even arbitrarily close connection radii. For example, a line of labelled points at spacings \(t-\eta\) and \(t+\eta\) gives an entire connected chain followed by isolated points at threshold \(t>0\). Both distances and minimax radii can be arbitrarily close as \(\eta\) decreases.

Reflecting every 32-coordinate profile through its \(1/2\) midpoint preserves squared distances exactly, so it leaves all labelled threshold partitions and nearest-neighbor geometry unchanged. The same reflection reverses the sign of every centered rank coordinate. Geometry alone therefore leaves evidence orientation unresolved. A causal evidence-use conclusion needs a downstream contrast. The two mathematical reflection identities are checked independently in Lean.

## Public aggregate arithmetic

The signed H0 receipt contains \(m\), the originally computed binary64 \(r\), and an exact rational \(M\). Roundoff from the original RMS is covered before taking bounds. The script assumes ordinary IEEE binary64 subtraction, division, multiply, nonnegative summation and square root accurate within one ulp. Set \(u=2^{-52}\). It restricts the public calculation to \(m<2^{20}\) and \(2^{-64}\le M\le 1\), with a separate exact zero case.

- Subtraction of two represented operands is within relative \(u\) for normal results. A subnormal difference is an exact multiple of the minimum subnormal and is representable. Taking absolute values and the maximum leaves \(\widehat M/M\) within \(u\) of one. Dividing each rounded difference by \(\widehat M\) yields normalized values within \(4u\) absolute of the exact normalized differences, including rounded division.
- Their rounded squares differ by at most \(10u\) from the true normalized squares. A nonnegative addition tree of up to \(m\) terms contributes at most \(2mu\) to the normalized mean, and division by the exactly represented \(m\) adds at most \(2u\).
- The rounded square root, its final multiply, and replacing \(\widehat M\) by exact \(M\) allow \(16u\) more for the normalized reported square. The largest normalized difference is 1, so the root and final multiply stay safely normal in the checked domain. The script uses the looser combined enclosure \(16(m+8)uM^2\) around the exact binary64 value \(r^2\).

After that enclosure the arithmetic is rational. The upper square root is rounded outward with integer arithmetic and decimal display endpoints are rounded outward as well. The replay establishes a smaller late integrated labelled disagreement in 20 of 24 individual fit/arm/fold cells and in the pooled mean of each of the four source/arm groups. The remaining four individual cell comparisons are unresolved by these aggregate bounds. These are deterministic statements about the frozen profiles and receipt under the stated arithmetic assumptions. They carry no sampling interval, fixed-threshold identification or causal score claim.

## Reproduction

Run `sh check.sh /path/to/built/mathlib /absolute/path/to/lean` for Lean 4.23.0 and its exact axiom log. Run `python3 -B -W error check_public_bounds.py PATH/held-profile-h0.safe.json` for the public-only arithmetic replay. No labelled pair radii or article-level profiles are needed.
