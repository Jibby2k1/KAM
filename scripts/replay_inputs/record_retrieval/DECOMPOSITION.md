# Exactly when a retrieved value wins both complementary worlds

Let \(m_0\) and \(m_1\) be the reader's raw B-minus-A logit margin when it is forced to read a single A or B payload, respectively. Its center is \(c=(m_0+m_1)/2\), and its correctly oriented value contrast is \(g=(m_1-m_0)/2\). The address does not see the values, so the two complement worlds use the same row weights. They put the same combined mass \(r\) on all records that carry the correct label in their respective worlds. This includes the target row and any same-label rows.

The signed margins for the two worlds are exactly \(g(2r-1)+c\) and \(g(2r-1)-c\). Both margins are strictly correct precisely when

\[
g(2r-1)>|c|.
\]

If \(g>0\), this is equivalent to correct-label mass exceeding \((1+|c|/g)/2\). The equality boundary is a tie case. The two forced-payload responses therefore let us identify whether a model's failure is compatible with weak value orientation, a large answer bias, or too little routing mass on compatible records. A row can rank first and still give the wrong answer if incorrect labels hold the remaining mass. Correct answer labels can also come from the wrong record when the payload is shared.

The factorization uses an affine readout of two shared payload vectors and routing weights invariant to label flips. It does not apply as written to the earlier raw-token models, where record values can affect query and key states. Lean checks the exact identities and strict threshold. [Lean source](PairedReadDecomposition.lean) · [Axiom audit](lean-verification.txt)
