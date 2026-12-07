# The geometry of the radial key penalty

For a query \(q\), a key \(k\), and a fixed diagonal metric \(M\), expand the distance score.

\[
-\tfrac12 \|q-k\|_M^2
  = q^\mathsf{T}Mk - \tfrac12 k^\mathsf{T}Mk - \tfrac12 q^\mathsf{T}Mq.
\]

The query term is shared across the keys in a row, so it disappears from softmax odds. A fixed positive bandwidth divides every term by the same positive number. It changes the probabilities while preserving the ordering.

For example, let the dot margin for A over B be 0.3 and let A's key penalty be 0.5 larger than B's. The radial margin is \(0.3-0.5=-0.2\), so B wins. For the same fixed keys, the penalty multiplies A's odds over B by \(\exp(-0.5)\). The shift is shared across queries, even when their original odds differ.

In a two-key diagram, dot and radial have parallel decision boundaries. Shifting the query and both keys together preserves squared distances and radial odds. In dot attention the same move changes the margin by the metric projection of the shift onto the difference of the keys. The invariance concerns fixed projected states, with no claim about shifting a full model's input embeddings.

The penalty also has an exact dot representation. Add a constant 1 to each query and the negative key energy as one extra key coordinate. This recovers every radial score up to the shared query term. The representation constraint matters when the comparison holds the original bank and width fixed.

[Move the query in the interactive diagram](https://www.raulv.dev/KAM/retrieval-boundary.html) · [Pairwise odds and reversal in Lean](KeyEnergy.lean) · [Coordinate changes and affine lift in Lean](CoordinateGeometry.lean)

The diagram illustrates the score rule with two constructed keys. A change in score may alter what a head reads and still have little effect on what the model predicts. [TinyStories score-to-output measurements](https://www.raulv.dev/KAM/score-to-output.html)
