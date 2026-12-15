# Four scores distinguish a shared preference from an interaction

Imagine that an offset changes the competition between two keys A and B. If it acts only as a fixed preference for B, every query that sees both keys should shift their relative log odds by the same amount. **Four entries can disprove that explanation.**

![A shared preference versus a query-specific change and measured residual divergence on synthetic inputs](cycles.png)

In the first triangle, subtract A from B in the highlighted rows. Both differences are 2. In the second triangle they are 2 and 5. A constant preference cannot explain the discrepancy of 3.

## Why the test is exact on a causal mask

A query at position i can see keys 0 through i. View each visible entry as an edge between a query and a key. Following two keys and two queries around a rectangle gives a four-edge cycle. We use cycles in this graph, without projecting hidden states into two dimensions.

Write Δ for the change in log probability between two attention distributions with the same mask. With final row n and first key 0, compute

    C(i,j) = Δ(i,j) − Δ(i,0) − Δ(n,j) + Δ(n,0).

These four cells are visible for any j ≤ i ≤ n. If Δ is a sum of a row term and a key term, every C vanishes. Conversely, if all C vanish, rearrange the equation.

    Δ(i,j) = Δ(i,0) + [Δ(n,j) − Δ(n,0)].

The first term depends only on the query and the bracket only on the key. Row terms vanish under softmax. This gives an exact criterion, including the converse, for when a single vector of key preferences suffices. With L positions, (L−1)(L−2)/2 nontrivial anchored rectangles remain. At length two this test has no power.

## What fraction can a shared preference explain?

Let P be attention with the learned offset and R attention after setting it to zero **without shifting the query**. This last condition differs from the [exact reparameterization](../key-preference/), which permits a query shift. Here only the keys can receive an extra score.

Fit one number per key, shared by all visible rows of its sequence and head. Form T by tilting R by those scores and normalizing each row. Minimizing the sum of KL(P ‖ T) over rows gives a convex problem. The derivative for each key is its total received mass under T minus that under P. We adjust the preferences until the totals agree. This uses every query, including later ones, so it is a retrospective explanatory bound. It must not be used to score autoregressive predictions.

The fitted log ratio log T − log R is a row term plus a column term. Its inner product with P − T is zero because both sets of totals match. Expanding the logarithms gives

    KL(P ‖ R) = KL(P ‖ T) + KL(T ‖ R).

The first term is the unexplained part. [Lean proofs](Cycles.lean) establish the cycle criterion and the KL identity given the additive ratio and cancellation conditions. [Axiom audit](Cycles.log). The optimizer and convergence checks are numerical.

## What the simulated queries show

We used actual curve coefficients at two checkpoints with common synthetic normal queries and keys, eight sequences of length 32 per block and three heads, across 64 models. Values below are millionths of a nat per row. The residual fractions use ratios of pooled sums.

| Update | Total KL | Residual KL | Fraction remaining |
|---|---:|---:|---:|
| 128 | 1.814 | 1.601 | 88.26% |
| 512 | 8.187 | 7.213 | 88.10% |

**A large residual alone does not establish learned specialization.** After seeing these fractions we randomly reversed the sign of each row's score change while preserving its size. Eight repetitions averaged 89.55% and 89.57% remaining. Query-specific variation is common on these artificial inputs. A claim about learned circuits would need a stronger control and real activations.

We checked each projection against a separate Newton solve with one key fixed to remove the arbitrary constant. The largest discrepancy in mean residual KL was below 2.9 × 10⁻¹⁷. Marginal error was below 10⁻¹². Known key-only changes left less than 10⁻¹² residual KL on every check. These results concern attention distributions, not task accuracy.

[Aggregate scores](summary.csv) · [Sign controls](null.csv) · [Plot code](plot.py). The column fraction_remaining is residual divided by total. The group labels O and P denote random perpendicular and diagonal directions, N and C original and centered training.
