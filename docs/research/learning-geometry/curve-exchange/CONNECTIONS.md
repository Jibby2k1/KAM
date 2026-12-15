# Three different ways to learn by parts

A piecewise response, a locally trained layer and a routed expert each divide the task differently. They answer different questions.

**Where should the rule bend?** [Kolmogorov–Arnold Networks](https://arxiv.org/abs/2404.19756) learn univariate functions on connections. [Yu and colleagues](https://arxiv.org/abs/2407.16674) found the strongest case in symbolic formulas and showed that part of it followed the spline activation. Our paired query uses two linear splines on learned projections in each plane, with a shared identity path. It can mix coordinates before scoring a key. A monotone spline on a finished scalar score cannot change its ranking. In contrast, bending the inputs can. For example, half the difference of |x+y| and |x−y| has the sign of xy and magnitude min(|x|,|y|). A single affine score cannot separate both diagonals of a square. This is a reason to test learning projections even if scalar calibration is ineffective.

**Where should the loss enter?** A local readout supplies a training signal before the entire stack finishes. [Greedy Local Learning for Language Model Pretraining](https://arxiv.org/abs/2610.04867) reports that objective placement matters and that an early multiple-token objective reduced the gap in one setting. In our two-block experiment the final loss alone gave the lowest mean perplexities within each architecture. Agreeing with the final gradient can be easy when both tasks see predictable formatting.

**Which examples need a different rule?** [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html) learned sparse conditional computation at scale. Our small two-expert demonstration used soft routing. Exchanging gate assignments hurt performance even when the learned routing rule failed under a shift. Routing can matter and still be a shortcut.

## A check on geometric explanations

Consider a quadratic cost x u² + y v², with x,y positive. Changing u by one from the origin costs x. Changing v by one costs y. The lengths are identical and either cost can be larger. A distance plot cannot resolve which change mattered. The [formal calculation](Credit.lean) is elementary, but it exposes the missing quantity, the sensitivity of the downstream loss.

For three substitutions let A, O and F denote strength, output direction and the input line. Assign credit by averaging marginal loss changes over all six orders. Subtracting the credits of A and O cancels the baseline, the joint A+O cost, F alone and the final cost. The answer is half of

    (loss(A) − loss(O)) + (loss(A,F) − loss(O,F)).

If A costs more in both contexts it must receive more credit. We can check this prediction without fitting a probe. [Lean audit](Credit.log).

For host correction r, donor d and a fixed projection P onto affine responses, use P r + d − P d. Applying P again gives P r because P² = P. Adding any affine term to d leaves the result unchanged. These identities concern the reference inputs. The changed first block can move the second block to new inputs. We do not assume the same projection holds there. [Proof](Transport.lean) · [Audit](Transport.log).
