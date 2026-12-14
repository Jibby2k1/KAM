# What can the base output layer reproduce?

The output layer turns a hidden vector into one score per token. A proposed extra score edit may partly point in directions the base layer can already produce. How much of the edit could we reproduce by shifting the hidden vector, allowing for a common offset on every token?

## A three-token example

Suppose a one-dimensional hidden shift changes scores in the direction $(2,0,1)$. Its centered direction is $(1,-1,0)$. We want the edit $(5,1,0)$, whose mean is 2. Subtracting the mean gives

$$
(3,-1,-2) = (2,-2,0) + (1,1,-2).
$$

A shift of 2 produces the first component up to a common offset. The second component is perpendicular to the centered direction, since $1-1+0=0$. The squared lengths are $14=8+6$. So the base layer can reproduce $8/14$ of the centered edit's squared length. This fraction describes geometry. It does not predict the change in log loss.

Now restrict the eligible tokens to the first two. The residual becomes $(1,1)$, a shared offset that leaves their relative odds unchanged. For these two tokens the same hidden shift exactly reproduces the requested score gap of 4. A large residual over the entire vocabulary can have no effect within a smaller set.

## Why the residual is minimal

Let $A$ be a fixed output matrix, $b$ a fixed bias, $u$ the original hidden vector and $d$ the desired score edit over a nonempty finite vocabulary. Write $Cx=x-\bar x\mathbf 1$ for subtracting the unweighted mean. Center each column of $A$ to obtain $W=CA$.

Choose a shift $h$ such that $r=Cd-Wh$ is perpendicular to every column of $W$. Such a shift always exists, including when there are redundant or zero columns. The fitted component $Wh$ can be implemented at the input to the output layer because

$$
A(u+h)+b = Au+b+Wh+\overline{Ah}\,\mathbf 1.
$$

The constant term cancels in every pairwise score difference. For any candidate shift $v$ and constant $t$, two perpendicular decompositions give

$$
\|d-Av-t\mathbf 1\|^2 =
\|r\|^2+\|W(h-v)\|^2+
n(\bar d-\overline{Av}-t)^2,
$$

where $n$ is vocabulary size. Choosing $v=h$ and $t=\bar d-\overline{Ah}$ attains the minimum. The fitted centered scores are unique even if several hidden shifts give those scores.

## Scope and verification

[Span.lean](Span.lean) treats the output matrix as a family of columns indexed by a finite set of hidden coordinates. Take all coordinates for an unrestricted shift. The proof constructs an orthogonal fit by adjoining one column at a time and handles a zero perpendicular component directly. The key results are `OutputSpan.existsFit`, `OutputSpan.energy`, `OutputSpan.errorSplit`, `OutputSpan.equalIff`, `OutputSpan.absorb`, `OutputSpan.gap`, `OutputSpan.translatedError` and `OutputSpan.attain`. Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 on the environment paths. The [script](proof.sh) treats warnings as errors and checks the [axiom audit](audit.log) for all 18 declarations.

The theorem permits an arbitrary shift immediately before the affine output layer. It does not guarantee that upstream layers can learn this shift, that a normalized hidden state can realize it, or that a single shift works for every input. A correction that also protects individual familiar-token probabilities imposes additional constraints. To measure the best fit on absent IDs alone, restrict the rows and center again. Full-vocabulary orthogonality need not survive that restriction. The theorem concerns exact real arithmetic and unweighted squared score error. The numerical example and the interpretation in probability space are explanatory.
