# Dot attention can retrieve the checkerboard value

Represent the two categorical fields with separate one-hot vectors and concatenate them. The dot score adds the two field matches. A key that matches both fields has score 2. Any other key has score at most 1. This gives a fixed exact address without requiring the queries or keys to encode the checkerboard answer.

If the two matches add \(a\) and \(b\) to the score, the four keys receive scores \(a+b,a,b,0\). The true cell and diagonally opposite cell hold the same label. The other two hold its opposite. Using signed values, exact softmax reads out the true-label-aligned margin

\[
\frac{e^{a+b}-e^a-e^b+1}{e^{a+b}+e^a+e^b+1} =
\frac{(e^a-1)(e^b-1)}{(e^a+1)(e^b+1)} .
\]

The margin is positive for any positive match weights. Dropping either field's match weight makes the margin zero. The score is additive in field matches, while softmax and the value read combine them into a product in this example. This is a constructive representational result for a pre-addressed table. Learning the one-hot representation from sequences, binding record tokens and handling unrelated distractors remain tasks for the trained model.

![The exact read margin vanishes if either field has zero match weight](../../../docs/demo/media/table-dot-bound.png)

Lean 4.23.0 compiles the dot ranking, factorization, positivity, and each missing-field endpoint with warnings treated as errors. [Lean source](TableDotRead.lean) · [Axiom audit](lean-verification.txt) · [Figure script](plot_bound.py)
