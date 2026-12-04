# The BF16 grid excludes the intended small signed edits

At the registered dose, **none of the 2,376 signed Natural Questions edits** can reach a direction cosine of 0.95. Each of the 594 evaluated checkpoint cells has four impossible signs. The result allows any finite BF16 outgoing row within the original upper dose. It holds even after dropping the interpolation rule, radial and midpoint conditions, and the requirement to match the four edit sizes. [Registered certificate](PROTOCOL.md) · [Exact aggregate](lattice.safe.json) · [Why the measured edits stopped](../nq_centered_tangent/RESULT.md)

![The conservative upper bounds for all four signed directions are below the required 0.95 alignment](../../../docs/demo/media/nq-tangent-lattice.png)

[Vector figure](../../../docs/demo/media/nq-tangent-lattice.pdf) · [Plot reproduction](plot_nq_lattice.py)

| Signed direction | Median cosine ceiling | 95th percentile of ceilings | Largest ceiling |
| --- | ---: | ---: | ---: |
| Evidence, positive | 0.839 | 0.890 | 0.9310 |
| Evidence, negative | 0.839 | 0.891 | 0.9309 |
| Orthogonal sham, positive | 0.842 | 0.898 | 0.9304 |
| Orthogonal sham, negative | 0.841 | 0.898 | 0.9307 |

These are conservative upper bounds on attainable cosine. The largest bound is **0.93096**, below the **0.95** requirement. A failed sign in even one required state rules out the per-article match. All 52 articles contain at least one such state, so the feasible article count is **zero** even when all 30 unevaluated states are treated as unresolved and the original common-cap restriction is removed.

## Why individual coordinate movement is insufficient

The typical signed target has **4,095 individually affordable coordinates out of 4,096**. Paying for all the needed coordinates together is the obstacle. Let $s_i$ be the smallest BF16 step in the intended sign at coordinate $i$, and let $D$ be the upper dose. The coordinates whose moves agree with the intended direction must fit within $\sum_{i\in S}s_i^2\le D^2$. Their total target energy bounds how well the realized edit can align, by Cauchy–Schwarz. One nonnegative price per unit of squared dose gives the explicit upper bound
\[
\sum_{i\in S}q_i^2\le \lambda D^2+\sum_i\max(q_i^2-\lambda s_i^2,0).
\]
The implementation checks sign-specific BF16 spacing from the archived words and evaluates the finite price bound with outward rounding. Lean checks the real inequalities. The fixture covers all 65,280 finite BF16 encodings, including signed zero, subnormals and the unequal adjacent spacing at exponent boundaries. [Lean proof](formal/SignedLatticeDose.lean) · [Axiom audit](formal/types-axioms.txt) · [Numerical fixture](fixture_lattice.py)

The certificate covers these directions, states and this dose. It establishes that choosing a different interpolation along the same directions cannot meet the required angular fidelity in this setting. Larger doses, higher-precision residual states and another intervention each change the experiment. No causal answer effects were evaluated here. [Native-scale crossed comparison](../nq_component_cube/PROTOCOL.md)

HPG CPU job `54138189` completed under UF-DSI in 16 seconds. The released aggregate SHA-256 is `3dc5b4da7f7bbc0b2ee36c208e5bfa1ebd7a54c4dfe4e80cd151ad2ed17b42ca`. The worker replayed the original provenance and 594-cell eligibility before issuing the bounds. It accessed no saved score values, ran no model forward, and wrote no edit plans. [Batch](lattice.sbatch) · [Owner replay](lattice_feasibility.py) · [Grid certificates](lattice_bound.py)
