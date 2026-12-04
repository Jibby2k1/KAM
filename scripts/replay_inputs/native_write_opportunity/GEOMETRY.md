# The geometry of withdrawing a value at a fixed address

In one native head, assign each selected token its already computed weight $p_i$ and value $v_i$. Use the same background centroid $c$ for an evidence edit and its matched same-article comparison. The background excludes both annotated spans. Replace every selected value in the edited span $R$ by $v_i+\alpha(c-v_i)$, using a common scalar within that edit. The head read moves by

$$
\Delta a_R=\alpha\sum_{i\in R}p_i(c-v_i).
$$

The score row, the shortlist and the weights are fixed. The weighted read of the other span is unchanged because the groups are disjoint. A common translation to all values translates the background centroid as well, leaving the displacement fixed. Thus the withdrawal depends on differences between selected evidence and background values. [Four checked finite identities](formal/SharedBackgroundWithdrawal.lean) · [Registered intervention](PROTOCOL.md)

## What matching controls

Write the stock outgoing residual as $r$ and each local projected edit as $\delta$. Its outgoing squared norm is $\|r\|^2+2\langle r,\delta\rangle+\|\delta\|^2$. Equal edit size and equal radial component preserve the outgoing norm across edits. In two dimensions, $r=(1,0)$ and $\delta=(0,\pm b)$ with $b>0$ have the same edit size and radial component. A downstream read of the second coordinate sees opposite effects. That is why the protocol matches the strength and radial component and leaves direction available to carry evidence. Lean checks the same conclusion for any transverse pair and real-linear readout. The empirical gate measures finite represented BF16 displacements after the actual projections and residual addition. [Lean source, six statements](formal/SharedBackgroundWithdrawal.lean) · [Axiom audit](formal/types-axioms.txt)
